# © Artur Czarnecki. All rights reserved.

"""AHS-W2-06: one production-mode controller call runs the whole adaptive lifecycle.

Arms run on the Execution-owned port, amounts are settled by the Execution-owned accounting and every
store is durable. Only the adapter's production guard is widened for the seam port.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.evaluation_contracts import EvalDataset, EvalScenario
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.llm_adapters.base.usage_log import LLMAdapterUsageLog
from intergrax.memory.contracts.experience_consent import ExperienceEnvironment
from intergrax.memory.contracts.trusted_experience import ExperiencePermission, ExperienceScope
from intergrax.memory.experience_consent_registry import InMemoryExperienceConsentRegistry
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import AdasProductionExecution
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    SearchSelectionOutcome,
    W2AgentDesignObjective,
)
from intergrax.runtime.adaptive.agent_design_search.lab_experience_composition import (
    LabPublicationConsent,
    build_lab_experience_service,
    compose_lab_experience,
    compose_lab_w2_search_controller,
)
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import OwnerAggregateAccountingAdapter
from intergrax.runtime.adaptive.agent_design_search.promotion_composition import (
    AdasPromotionStores,
    compose_lab_adas_promotion,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import PromotionStage
from intergrax.runtime.adaptive.agent_design_search.promotion_evidence import load_promotable_bundle
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasSelectionSettings
from intergrax.runtime.adaptive.agent_design_search.selection_report import SQLiteSelectionReportStore
from intergrax.runtime.adaptive.agent_design_search.selection_robustness import RobustnessPolicy
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
    SQLiteExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import AdasStage
from intergrax.runtime.adaptive.agent_design_search.stage_records import (
    AdasStageStatus,
    SQLiteAdasStageRecordStore,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.w2_store import SQLiteW2Store
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from intergrax.runtime.adaptive.control_plane_governance import DirectAhiTenantScopeResolver
from intergrax.runtime.adaptive.profile_mutation_store import SQLiteAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import SQLiteProfileActivePointerStore
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore, SQLiteProfileVersionStore
from intergrax.runtime.adaptive.signal_store import SQLiteSignalStore
from intergrax.runtime.adaptive.verification_models import VerificationContext
from intergrax.runtime.execution.budget.owner_accounting_factory import build_owner_accounting
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from intergrax.runtime.task.task import Task, TaskResult
from intergrax.runtime.task.task_contract import TaskExecutionMetrics, TaskIsolationSummary, TaskResultSummary
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.runtime.task.task_state import TaskState
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner
from tests.unit.runtime.adaptive.agent_design_search.cost_bound import fixture_cost_bound
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import (
    LAB_DATASET_DIGEST,
    LAB_MARKERS,
    LAB_TASK_INPUT,
    lab_admission,
    lab_evaluator,
)
from tests.unit.runtime.adaptive.agent_design_search.root_port_seam import accept_seam_ports, seam_root_execution_port
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import AdasLabBudgetLedger
from tests.unit.runtime.adaptive.agent_design_search.test_static_gate import w2_objective
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import (
    _Approvals,
    _Events,
    _Evidence,
    _Policy,
    _World,
)
from tests.unit.runtime.adaptive.agent_design_search.w2_settings_fixture import lab_w2_settings

pytestmark = pytest.mark.integration

_PRICE_TABLE = Path(__file__).resolve().parents[4] / "fixtures" / "ahs_xp_02" / "example_price_table.json"
_SCOPE = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}
_HELD_OUT_INPUT = "held out question about merging branch results"
_HELD_OUT = EvalDataset(
    dataset_id="ds-held-out",
    version="1",
    scenarios=tuple(
        EvalScenario(
            scenario_id=f"held-out-merge-scenario-{index}",
            input_payload={"task_input": _HELD_OUT_INPUT},
            expected={"marker": marker},
        )
        for index, marker in enumerate(LAB_MARKERS)
    ),
)


def _validated_selection() -> dict[str, Any]:
    """Full production-mode robustness policy with held-out validation and repeat runs."""
    return {
        "selection": AdasSelectionSettings(
            policy=SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),)),
            blinding_salt=b"0123456789abcdef",
            robustness=RobustnessPolicy(validation_dataset=_HELD_OUT),
        ),
        # The W3 ranking requires measured safety on every arm.
        "validation_evaluator": lab_evaluator(dataset=_HELD_OUT, safety=True),
        "validation_task_input": _HELD_OUT_INPUT,
        "repeat_runs": 1,
    }


class _Host:
    """Canonical host double: both admitted changes add the marker the baseline lacks."""

    def __init__(self, log: LLMAdapterUsageLog) -> None:
        self.log = log
        self.executions = 0
        self.inputs: list[str] = []

    async def answer(self, task: Task, configuration: dict[str, Any], run_id: Any) -> TaskResult:
        self.executions += 1
        self.inputs.append(str(task.message))
        call = self.log.begin_call(run_id=str(run_id))
        call.model = "lab-model-arm"
        self.log.end_call(call, input_tokens=1000, output_tokens=500)
        better = (
            configuration.get("merge_strategy") in (MergeStrategy.CONCAT, MergeStrategy.CONCAT.value)
            or configuration.get("max_parallel_nodes") is not None
        )
        return TaskResult(
            task_id=task.task_id,
            run_id=run_id,
            state=TaskState.COMPLETED,
            answer=" ".join(LAB_MARKERS if better else LAB_MARKERS[:1]),
            summary=TaskResultSummary(
                isolation=TaskIsolationSummary(sandbox_session_id="sbx"),
                metrics=TaskExecutionMetrics(total_tokens=1500, cost=0.01),
            ),
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )


class _ConfiguredHost:
    def __init__(self, host: _Host, configuration: dict[str, Any]) -> None:
        self._host = host
        self._configuration = configuration

    async def execute(self, task: Task, *, run_id: Any = None, **_: Any) -> TaskResult:
        return await self._host.answer(task, self._configuration, run_id)


class _AppliedRunner(UnifiedTaskRunner):
    def __init__(self, host: _Host, configuration: dict[str, Any]) -> None:
        super().__init__(_ConfiguredHost(host, dict(configuration)))  # type: ignore[arg-type]
        self.applied_configuration = dict(configuration)


class _Factory:
    supported_configuration_fields = frozenset({"merge_strategy", "max_parallel_nodes"})

    def __init__(self, host: _Host) -> None:
        self._host = host

    def __call__(self, _budget: object, configuration: dict[str, Any]) -> _AppliedRunner:
        return _AppliedRunner(self._host, configuration)


def _lab_environment() -> ExperienceEnvironment:
    return ExperienceEnvironment.LAB


def _objective(profiles: InMemoryProfileVersionStore) -> W2AgentDesignObjective:
    base = w2_objective(profiles).model_dump()
    base["dataset_content_digest"] = LAB_DATASET_DIGEST
    base["aggregate_limits"].update(
        {
            # Baseline, two singles and the composite, each with a validation and a repeat run.
            "max_root_executions": 12,
            "aggregate_token_allowance": 100_000.0,
            "aggregate_monetary_allowance": 1_000.0,
            "deadline_at": datetime.now(UTC) + timedelta(hours=1),
        }
    )
    return W2AgentDesignObjective.model_validate(base)


def test_one_controller_call_runs_every_stage_on_the_execution_owned_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_seam_ports(monkeypatch)
    host = _Host(LLMAdapterUsageLog())
    profiles = InMemoryProfileVersionStore()
    objective = _objective(profiles)
    archive = SQLiteAgentDesignArchive(tmp_path / "archive.db")
    store = SQLiteW2Store(tmp_path / "w2.db")
    settings = lab_w2_settings(
        tmp_path,
        retrieval=True,
        production_mode=True,
        **_validated_selection(),
    )
    experience_port = build_lab_experience_service(
        str(tmp_path / "experience.db"), archive=archive, environment=_lab_environment
    )
    experience_port.grant(ExperienceScope(**_SCOPE), "user-1", ExperiencePermission.READ)
    experience_port.grant(ExperienceScope(**_SCOPE), "feedback-1", ExperiencePermission.READ)
    experience_port.grant(ExperienceScope(**_SCOPE), "feedback-1", ExperiencePermission.ADMINISTER)
    experience = compose_lab_experience(
        port=experience_port,
        journal=SQLiteExperienceUsageJournal(tmp_path / "usage.db"),
        archive=archive,
        identity=RequestIdentity(tenant_id="tenant-a", user_id="user-1"),
        feedback_caller_id="feedback-1",
    )
    owner = build_owner_accounting(
        db_path=tmp_path / "accounting.db",
        price_table_path=_PRICE_TABLE,
        execution_usage_logs=[host.log],
    )
    controller = compose_lab_w2_search_controller(
        settings=settings,
        experience=experience,
        archive=archive,
        store=store,
        static_gate=AgentStaticGate(profiles),
        evaluator=lab_evaluator(safety=True),
        ledger=AdasLabBudgetLedger(),
        accounting=OwnerAggregateAccountingAdapter(owner),
        cost_bound=fixture_cost_bound(per_1k=2.0),
        task_input=LAB_TASK_INPUT,
        admission_context=lab_admission(),
        production_execution=AdasProductionExecution(
            seam_root_execution_port(_Factory(host)),  # type: ignore[arg-type]
            agent_id="agent-1",
            user_id="user-1",
        ),
    )

    result = asyncio.run(controller.run(objective))

    assert result.status == "completed"
    assert result.stop_reason == "composite_verified"
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert result.selected_candidate_id is not None
    # Every arm, validation and repeat run was a real execution on the port.
    assert host.executions == 12
    # Four arms, each with two tuning runs and one run of the held-out input.
    assert sorted(host.inputs) == sorted([LAB_TASK_INPUT] * 8 + [_HELD_OUT_INPUT] * 4)
    assert len(set(result.execution_ids)) == 12
    assert result.resource_accounting.tokens_consumed == 12 * 1500.0

    records = settings.stage_records.records(search_run_id=result.search_run_id, **_SCOPE)
    completed = {item.stage for item in records if item.status is AdasStageStatus.COMPLETED}
    assert {
        stage.value
        for stage in (
            AdasStage.BASELINE_RESOLUTION,
            AdasStage.EXPERIENCE_RETRIEVAL,
            AdasStage.BASELINE_EXECUTION,
            AdasStage.CANDIDATE_PROPOSAL,
            AdasStage.CANDIDATE_VALIDATION,
            AdasStage.EXPERIMENTAL_EXECUTION,
            AdasStage.EVALUATION,
            AdasStage.COMPOSITION,
            AdasStage.COMPOSITE_REEVALUATION,
            AdasStage.SELECTION,
            AdasStage.EVIDENCE_ARCHIVAL,
        )
    } <= completed
    # Diagnosis is not performed by this search; it is recorded as skipped, never as done.
    assert {item.stage for item in records if item.status is AdasStageStatus.SKIPPED} == {AdasStage.DIAGNOSIS.value}
    emitted = [item.event_kind or "" for item in settings.event_bus.history]
    for stage in completed:
        assert any(kind.endswith(f"agent_design.stage.{stage}.completed") for kind in emitted), stage

    bundle = load_promotable_bundle(archive, candidate_id=result.selected_candidate_id, **_SCOPE)
    assert bundle.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert SQLiteW2Store(tmp_path / "w2.db").get_search_result(result.search_run_id, **_SCOPE) == result
    reports = SQLiteSelectionReportStore(tmp_path / "reports.db")
    assert reports.get_run("tenant-a", "ws-a", result.search_run_id) is not None
    assert (
        SQLiteAdasStageRecordStore(tmp_path / "stages.db").records(search_run_id=result.search_run_id, **_SCOPE)
        == records
    )


class _OneChangeHost(_Host):
    """Only the merge change helps, so the winner is one change, which is what becomes experience."""

    async def answer(self, task: Task, configuration: dict[str, Any], run_id: Any) -> TaskResult:
        result = await super().answer(task, configuration, run_id)
        helps = (
            configuration.get("merge_strategy") in (MergeStrategy.CONCAT, MergeStrategy.CONCAT.value)
            and configuration.get("max_parallel_nodes") is None
        )
        return result.model_copy(update={"answer": " ".join(LAB_MARKERS if helps else LAB_MARKERS[:1])})


def test_published_experience_reaches_a_second_search_whose_winner_is_promoted_and_rolled_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_seam_ports(monkeypatch)
    host = _OneChangeHost(LLMAdapterUsageLog())
    profiles = SQLiteProfileVersionStore(tmp_path / "profiles.db")
    pointers = SQLiteProfileActivePointerStore(tmp_path / "profiles.db")
    objective = _objective(profiles)  # type: ignore[arg-type]
    pointers.swap_active(
        tenant_id="tenant-a",
        task_class="merge-lab",
        artifact_type=ProfileArtifactType.ORCHESTRATION,
        new_active_version_id=objective.baseline.baseline_version_id,
        expected_active_version_id=None,
    )
    archive = SQLiteAgentDesignArchive(tmp_path / "archive.db")
    store = SQLiteW2Store(tmp_path / "w2.db")
    journal = SQLiteExperienceUsageJournal(tmp_path / "usage.db")
    scope = ExperienceScope(**_SCOPE)
    experience_port = build_lab_experience_service(
        str(tmp_path / "experience.db"), archive=archive, environment=_lab_environment
    )
    experience_port.grant_publisher(scope, "user-1")
    experience_port.grant(scope, "user-1", ExperiencePermission.READ)
    experience_port.grant(scope, "feedback-1", ExperiencePermission.READ)
    experience_port.grant(scope, "feedback-1", ExperiencePermission.ADMINISTER)
    consent = InMemoryExperienceConsentRegistry(environment=_lab_environment)
    consent.record_consent("test-explicit-consent", scope, granted_by="operator")
    experience = compose_lab_experience(
        port=experience_port,
        journal=journal,
        archive=archive,
        identity=RequestIdentity(tenant_id="tenant-a", user_id="user-1"),
        feedback_caller_id="feedback-1",
        publication_consent=LabPublicationConsent(consent_ref="test-explicit-consent", **_SCOPE),
        consent_registry=consent,
    )

    def search(name: str) -> Any:
        directory = tmp_path / name
        directory.mkdir()
        owner = build_owner_accounting(
            db_path=directory / "accounting.db",
            price_table_path=_PRICE_TABLE,
            execution_usage_logs=[host.log],
        )
        controller = compose_lab_w2_search_controller(
            settings=lab_w2_settings(directory, retrieval=True, production_mode=True, **_validated_selection()),
            experience=experience,
            archive=archive,
            store=store,
            static_gate=AgentStaticGate(profiles),  # type: ignore[arg-type]
            evaluator=lab_evaluator(safety=True),
            ledger=AdasLabBudgetLedger(),
            accounting=OwnerAggregateAccountingAdapter(owner),
            cost_bound=fixture_cost_bound(per_1k=2.0),
            task_input=LAB_TASK_INPUT,
            admission_context=lab_admission(),
            production_execution=AdasProductionExecution(
                seam_root_execution_port(_Factory(host)),  # type: ignore[arg-type]
                agent_id="agent-1",
                user_id="user-1",
            ),
        )
        return asyncio.run(controller.run(objective))

    first = search("first")
    second = search("second")

    usage = journal.for_search(search_run_id=second.search_run_id, **_SCOPE)
    assert any(item.used_experience_ids for item in usage)
    assert first.search_run_id != second.search_run_id
    assert second.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert second.selected_candidate_id is not None

    approvals = _Approvals()
    events, evidence, policy = _Events(), _Evidence(), _Policy()
    composition = compose_lab_adas_promotion(
        stores=AdasPromotionStores(
            archive=archive,
            profile_versions=profiles,
            active_pointers=pointers,
            profile_mutations=SQLiteAdaptiveProfileMutationStore(tmp_path / "profiles.db"),
            signals=SQLiteSignalStore(tmp_path / "signals.db"),
            journal_path=tmp_path / "journal.db",
            registrations_path=tmp_path / "registrations.db",
            stage_approvals_path=Path(approvals.directory.name) / "approvals.db",
        ),
        control_plane=ControlPlaneMutationAuthorizationBoundary(evaluator=policy),
        tenant_resolver=DirectAhiTenantScopeResolver(),
        events=events,
        evidence=evidence,
        rollback_window=timedelta(hours=1),
        environment=_lab_environment,
    )
    world = _World(
        composition.bridge, profiles, pointers, approvals, events, evidence, policy, second.selected_candidate_id
    )

    world.promote(PromotionStage.SHADOW)
    world.promote(PromotionStage.CANARY)
    activation = world.promote(PromotionStage.PRODUCTION)
    assert world.active() == activation.request.target_version_id

    (verified,) = composition.resume_verifications(
        RequestIdentity(tenant_id="tenant-a", user_id="operator-a"),
        context=VerificationContext(),
        now=datetime.now(UTC),
        **_SCOPE,
    )
    assert verified.refusal is None and verified.result is not None
    assert verified.result.pending  # no signals of the activated configuration yet

    world.rollback(activation)
    assert world.active() == objective.baseline.baseline_version_id
