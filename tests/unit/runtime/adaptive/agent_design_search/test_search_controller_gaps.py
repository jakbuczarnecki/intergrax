# © Artur Czarnecki. All rights reserved.

"""Durable accounting, durable journal, scenario measurements, sealed policy and publication."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.contracts.canonical_payload_hash import canonical_json_bytes
from intergrax.memory.contracts.experience_consent import (
    ExperienceConsentDenied,
    ExperienceEnvironment,
    ExperiencePublicationGrant,
)
from intergrax.memory.contracts.trusted_experience import ExperienceScope
from intergrax.memory.experience_consent_registry import InMemoryExperienceConsentRegistry
from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import AdasTrialObservation
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AdasArmOutput
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    SearchSelectionOutcome,
    compute_evidence_bundle_digest,
    evidence_bundle_id_for_candidate,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
    AdasScenarioResult,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasExperimentLimits,
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import SelectionCriterion
from intergrax.runtime.adaptive.agent_design_search.resource_economics import AdasEconomicReport
from intergrax.runtime.adaptive.agent_design_search.search_controller import (
    AdasAccountingSettings,
    AdasPublicationSettings,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    SQLiteAdasAggregateAccounting,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_trial_journal import SQLiteAdasTrialJournal
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import lab_evaluator
from tests.unit.runtime.adaptive.agent_design_search.test_experience import (
    _IDENTITY,
    _RETENTION,
    _Authority,
    _world,
)
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import (
    FinalResponseLabRootPort,
    _lab_search,
)
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller_wiring import _selection


class _RecordingPort(FinalResponseLabRootPort):
    def __init__(self) -> None:
        super().__init__()
        self.requests: list[AdasRootExecutionRequest] = []

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        self.requests.append(request)
        return await super().execute_root(request)


class _CancelledPort(_RecordingPort):
    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        raise asyncio.CancelledError


def _durable(tmp_path: Path, objective, *, max_executions: int = 10):
    store = SQLiteAdasAggregateAccounting(tmp_path / "accounting.db")
    scope = AdasExperimentScope.from_envelope(objective.envelope)
    store.open_scope(scope, AdasExperimentLimits(max_executions, 1_000.0, 10.0, datetime.now(UTC) + timedelta(hours=1)))
    return store, scope


def _accounting(store) -> AdasAccountingSettings:
    return AdasAccountingSettings(accounting=store, max_tokens_per_execution=100, max_monetary_per_execution=1.0)


@pytest.mark.asyncio
async def test_each_arm_is_reserved_and_settled_durably(tmp_path: Path) -> None:
    port = _RecordingPort()
    controller, objective, _, _ = _lab_search(port)
    store, scope = _durable(tmp_path, objective)
    controller._accounting = _accounting(store)
    result = await controller.run(objective)
    store.close()
    assert result.status == "completed"
    assert [request.admitted_run_budget.max_total_tokens for request in port.requests] == [100, 100]
    usage = SQLiteAdasAggregateAccounting(tmp_path / "accounting.db").read_usage(scope)
    assert (usage.executions, usage.tokens, usage.monetary) == (2, 20.0, 0.02)


@pytest.mark.asyncio
async def test_refused_reservation_dispatches_nothing(tmp_path: Path) -> None:
    port = _RecordingPort()
    controller, objective, _, _ = _lab_search(port)
    store, _ = _durable(tmp_path, objective, max_executions=0)
    controller._accounting = _accounting(store)
    result = await controller.run(objective)
    assert result.status == "failed"
    assert "executions_exhausted" in str(result.model_dump(mode="json"))
    assert port.requests == []


@pytest.mark.asyncio
async def test_refused_candidate_reservation_keeps_the_baseline_only(tmp_path: Path) -> None:
    port = _RecordingPort()
    controller, objective, _, _ = _lab_search(port)
    store, scope = _durable(tmp_path, objective, max_executions=1)
    controller._accounting = _accounting(store)
    result = await controller.run(objective)
    assert result.status == "failed"
    assert [request.label for request in port.requests] == ["baseline"]
    assert store.read_usage(scope).executions == 1


@pytest.mark.asyncio
async def test_failed_settlement_is_not_a_success(tmp_path: Path) -> None:
    controller, objective, _, _ = _lab_search(_RecordingPort())
    store, scope = _durable(tmp_path, objective)

    class _SettleFails:
        reserve = store.reserve

        def settle(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("store down")

    controller._accounting = _accounting(_SettleFails())
    result = await controller.run(objective)
    assert result.status == "failed"
    assert result.selection_outcome is not SearchSelectionOutcome.SELECT_CANDIDATE
    # The reservation stays charged at its upper bound.
    assert store.read_usage(scope).tokens == 100.0


@pytest.mark.asyncio
async def test_cancelled_dispatch_settles_unknown(tmp_path: Path) -> None:
    controller, objective, _, _ = _lab_search(_CancelledPort())
    store, scope = _durable(tmp_path, objective)
    controller._accounting = _accounting(store)
    with pytest.raises(asyncio.CancelledError):
        await controller.run(objective)
    assert store.read_usage(scope).tokens is None


def test_accounting_bounds_must_be_known() -> None:
    with pytest.raises(ValueError):
        AdasAccountingSettings(accounting=None, max_tokens_per_execution=0, max_monetary_per_execution=1.0)
    with pytest.raises(ValueError):
        AdasAccountingSettings(accounting=None, max_tokens_per_execution=1, max_monetary_per_execution=float("inf"))


@pytest.mark.asyncio
async def test_journal_keeps_trials_across_restart(tmp_path: Path) -> None:
    controller, objective, _, _ = _lab_search(_RecordingPort())
    scope = AdasExperimentScope.from_envelope(objective.envelope)
    result = await controller.run(objective)
    archive_bundle_id = evidence_bundle_id_for_candidate(result.generated_candidate_ids[0])
    bundle = controller._archive.get_sealed_evidence_bundle(
        archive_bundle_id, tenant_id="tenant-a", workspace_id="ws-a"
    )
    trial = AdasTrialObservation(
        candidate_id="c1",
        gate_passed=True,
        evaluation=bundle.evaluation_result,
        selection_outcome=SearchSelectionOutcome.ABSTAIN,
        tokens_consumed=10.0,
    )
    with SQLiteAdasTrialJournal(tmp_path / "journal.db") as journal:
        journal.record(scope, AdasTrialObservation(candidate_id="c1", gate_passed=True, unevaluated=True))
        journal.record(scope, AdasTrialObservation(candidate_id="c2", gate_passed=False))
        journal.record(scope, trial)
    with SQLiteAdasTrialJournal(tmp_path / "journal.db") as journal:
        first, second = journal.history(scope)
        assert first == trial
        assert second.candidate_id == "c2" and second.monetary_consumed is None
        assert journal.history(replace(scope, workspace_id="other")) == ()


def test_journal_never_overwrites_an_economic_report(tmp_path: Path) -> None:
    scope = AdasExperimentScope("tenant-a", "ws-a", "scope")
    report = AdasEconomicReport(1, 0, None, 0.5, None, "unknown tokens", ("exec_1",))
    with SQLiteAdasTrialJournal(tmp_path / "journal.db") as journal:
        sink = journal.economics_sink(scope)
        sink("run_1", report)
        sink("run_1", report)
        with pytest.raises(ValueError):
            sink("run_1", replace(report, total_monetary=0.0))
        assert journal.economics(scope) == (("run_1", report),)


def test_port_measurements_reach_the_eval_run_and_absent_ones_stay_unknown() -> None:
    evaluator = lab_evaluator()
    scenarios = evaluator._dataset.scenarios
    measured = tuple(
        AdasScenarioResult(scenario_id=item.scenario_id, final_response="x", tokens=7, cost=0.25, latency_ms=12.0)
        for item in scenarios
    )
    arm = AdasArmOutput(
        execution_id="exec_1",
        final_response="x",
        configuration_digest="a" * 64,
        tokens_consumed=7.0,
        scenario_outputs=measured,
    )
    run = evaluator._run("tenant-a", arm)
    assert run.metrics().total_cost == pytest.approx(0.25 * len(scenarios))
    assert run.metrics().mean_latency_ms == pytest.approx(12.0)
    unmeasured = evaluator._run("tenant-a", replace(arm, scenario_outputs=()))
    assert all(item.cost is None and item.latency_ms is None and item.tokens is None for item in unmeasured.telemetry)


@pytest.mark.asyncio
async def test_selection_policy_is_sealed_and_bound_by_the_digest() -> None:
    controller, objective, _, archive = _lab_search(_RecordingPort())
    controller._selection = _selection(SelectionCriterion.QUALITY)
    result = await controller.run(objective)
    bundle = archive.get_sealed_evidence_bundle(
        evidence_bundle_id_for_candidate(result.generated_candidate_ids[0]),
        tenant_id="tenant-a",
        workspace_id="ws-a",
    )
    assert bundle.selection_policy["policy"]["priority"][0]["criterion"] == "quality"
    assert result.stop_reason.endswith(bundle.selection_policy["decision_digest"])
    assert "blinding" not in str(dict(bundle.selection_policy))
    stripped = bundle.model_copy(update={"selection_policy": None, "bundle_digest": None})
    assert compute_evidence_bundle_digest(stripped) != bundle.bundle_digest


@pytest.mark.asyncio
async def test_bundle_without_selection_keeps_the_earlier_digest_shape() -> None:
    controller, objective, _, archive = _lab_search(_RecordingPort())
    result = await controller.run(objective)
    bundle = archive.get_sealed_evidence_bundle(
        evidence_bundle_id_for_candidate(result.generated_candidate_ids[0]),
        tenant_id="tenant-a",
        workspace_id="ws-a",
    )
    payload = bundle.model_dump(mode="json")
    assert payload.pop("selection_policy") is None
    payload.pop("bundle_digest")
    assert hashlib.sha256(canonical_json_bytes(payload)).hexdigest() == bundle.bundle_digest


def _grant(objective):  # type: ignore[no-untyped-def]
    scope = ExperienceScope(objective.tenant_id, objective.workspace_id)
    registry = InMemoryExperienceConsentRegistry(environment=lambda: ExperienceEnvironment.LAB)
    registry.record_consent("gap-consent", scope, granted_by="operator")
    return registry.authorize("gap-consent", scope)


def test_publication_cannot_be_enabled_without_a_memory_issued_grant() -> None:
    controller, _, _, _ = _lab_search(_RecordingPort())
    with pytest.raises(TypeError):
        AdasPublicationSettings(object(), _IDENTITY, _RETENTION, None)  # type: ignore[arg-type]
    with pytest.raises(ExperienceConsentDenied):
        ExperiencePublicationGrant(consent_ref="x", scope=ExperienceScope("tenant-a", "ws-a"), verify=lambda *_: None)
    with pytest.raises(TypeError):
        type(controller)(
            archive=controller._archive,
            static_gate=controller._static_gate,
            strategy=controller._strategy,
            experiment_bridge=controller._bridge,
            evaluator=controller._evaluator,
            policy=controller._policy,
            task_input="t",
            baseline_merge_strategy=controller._baseline_merge,
            admission_context=controller._admission_context,
            publication=object(),  # type: ignore[arg-type]
            production_mode=False,
        )


class _Denies(_Authority):
    def authorize_publication(self, reference):
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize("consents", [True, False])
async def test_experience_is_published_only_with_authority_consent(consents: bool) -> None:
    controller, objective, _, archive = _lab_search(_RecordingPort())
    world = _world(archive)
    if not consents:
        world.memory._authority = _Denies()
    controller._publication = AdasPublicationSettings(world.memory, _IDENTITY, _RETENTION, _grant(objective))
    published: list[str] = []
    publish = world.memory.publish

    def recording(identity, **kwargs):
        reference = publish(identity, **kwargs)
        published.append(reference.candidate_id)
        return reference

    world.memory.publish = recording
    result = await controller.run(objective)
    assert result.status == "completed"
    assert result.selection_outcome is not SearchSelectionOutcome.ABSTAIN
    assert published == (list(result.generated_candidate_ids) if consents else [])
