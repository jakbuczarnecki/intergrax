# © Artur Czarnecki. All rights reserved.

"""AHS-W4-01: experience identity, stage lifecycle events, fail-closed hook dispatch."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import AdasChangeScope
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    AdasExperienceReference,
    ExperienceDelta,
    ExperienceOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experience_record import (
    AdasExperienceRecord,
    ExperienceRecordError,
)
from intergrax.runtime.adaptive.agent_design_search.hooks import (
    AgentDesignHookRejection,
    AgentDesignHookVerdict,
)
from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import (
    AdasStage,
    AdasStageEvent,
    AdasStageEventError,
    AdasStageRunner,
    AdasStageScope,
    AdasStageStatus,
    HookInput,
    HumanReviewDecision,
    RuntimeBusStageEventSink,
    StageHookRegistration,
    StageHookResult,
    StageWorkResult,
)
from intergrax.runtime.events.event_bus import RuntimeEventBus
from pydantic import ValidationError

pytestmark = pytest.mark.unit

_OBSERVED = datetime(2026, 1, 1, tzinfo=UTC)


def _reference(**overrides: object) -> AdasExperienceReference:
    values: dict[str, object] = {
        "tenant_id": "tenant-a",
        "workspace_id": "ws-1",
        "task_class": "support",
        "domain": "billing",
        "objective_id": "obj-1",
        "objective_digest": "d" * 64,
        "search_run_id": "run-1",
        "candidate_id": "cand-1",
        "lineage_id": "lin-1",
        "parent_candidate_id": None,
        "baseline_version_id": "base-1",
        "baseline_configuration_digest": "b" * 64,
        "candidate_configuration_digest": "c" * 64,
        "delta": ExperienceDelta("model_id", "m1", "m2"),
        "change_scope": next(iter(AdasChangeScope)),
        "outcome": ExperienceOutcome.VERIFIED_IMPROVEMENT,
        "evidence_bundle_id": "bundle-1",
        "evidence_bundle_digest": "e" * 64,
        "baseline_evaluation_digest": "1" * 64,
        "candidate_evaluation_digest": "2" * 64,
        "observed_at": _OBSERVED,
    }
    values.update(overrides)
    return AdasExperienceReference(**values)  # type: ignore[arg-type]


def _record(reference: AdasExperienceReference | None = None, **overrides: object) -> AdasExperienceRecord:
    values: dict[str, object] = {
        "reference": reference or _reference(),
        "strategy_id": "propose-probe",
        "applicable_conditions": ("long_context",),
        "failure_mode_codes": ("timeout",),
        "provenance_refs": ("bundle-1", "run-1"),
        "fresh_until": _OBSERVED + timedelta(days=30),
        "confidence": 0.8,
        "limitation_codes": ("lab_only",),
        "retention_days": 90,
        "deletion_requirement": "tenant_deletion",
    }
    values.update(overrides)
    return AdasExperienceRecord(**values)  # type: ignore[arg-type]


def _scope(**overrides: object) -> AdasStageScope:
    values: dict[str, object] = {
        "tenant_id": "tenant-a",
        "workspace_id": "ws-1",
        "objective_id": "obj-1",
        "search_run_id": "run-1",
        "baseline_agent_id": "agent-base",
        "task_class": "support",
        "correlation_id": "corr-1",
        "trace_id": "trace-1",
        "actor": "lab",
    }
    values.update(overrides)
    return AdasStageScope(**values)  # type: ignore[arg-type]


class _Collect:
    def __init__(self) -> None:
        self.events: list[AdasStageEvent] = []

    def emit(self, event: AdasStageEvent) -> None:
        self.events.append(event)


def _ok(refs: tuple[str, ...] = ("ref-out",)):
    return lambda: StageWorkResult(gate_passed=True, output_refs=refs)


# --- identity ---------------------------------------------------------------


def test_identity_is_deterministic_for_the_same_source() -> None:
    assert _record().experience_id == _record(_reference()).experience_id
    assert len(_record().experience_id) == 64


def test_identity_differs_across_tenants_and_workspaces() -> None:
    base = _record().experience_id
    assert _record(_reference(tenant_id="tenant-b")).experience_id != base
    assert _record(_reference(workspace_id="ws-2")).experience_id != base


@pytest.mark.parametrize(
    "change",
    [
        {"candidate_id": "cand-2"},
        {"search_run_id": "run-2"},
        {"evidence_bundle_digest": "f" * 64},
    ],
)
def test_identity_is_tied_to_search_candidate_and_evidence(change: dict[str, object]) -> None:
    assert _record(_reference(**change)).experience_id != _record().experience_id


def test_identity_ignores_mutable_retention_metadata() -> None:
    assert _record(confidence=0.1, retention_days=5).experience_id == _record().experience_id


def test_record_never_grants_permission() -> None:
    assert _record().grants_execution_permission is False


@pytest.mark.parametrize(
    "bad",
    [
        {"confidence": 1.5},
        {"confidence": 1},
        {"retention_days": 0},
        {"strategy_id": "Has Space"},
        {"provenance_refs": ()},
        {"provenance_refs": ("free text payload with spaces",)},
        {"limitation_codes": ("Not A Code",)},
        {"fresh_until": _OBSERVED},
        {"fresh_until": datetime(2027, 1, 1)},
    ],
)
def test_record_rejects_invalid_section_7_4_fields(bad: dict[str, object]) -> None:
    with pytest.raises(ExperienceRecordError):
        _record(**bad)


# --- events -----------------------------------------------------------------


def test_event_has_no_payload_field_and_requires_references_only() -> None:
    fields = set(AdasStageEvent.model_fields)
    assert "payload" not in fields and "data" not in fields
    with pytest.raises(ValidationError):
        AdasStageEvent(
            stage=AdasStage.SELECTION,
            status=AdasStageStatus.STARTED,
            event_id="e1",
            timestamp=_OBSERVED,
            scope=_scope(),
            payload={"x": 1},  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        AdasStageEvent(
            stage=AdasStage.SELECTION,
            status=AdasStageStatus.STARTED,
            event_id="e1",
            timestamp=_OBSERVED,
            scope=_scope(),
            references=("a long free text payload",),
        )


def test_event_scope_carries_baseline_agent_and_task_class() -> None:
    assert {"baseline_agent_id", "task_class", "tenant_id", "correlation_id", "trace_id"} <= set(
        AdasStageScope.model_fields
    )
    with pytest.raises(ValidationError):
        _scope(baseline_agent_id=" ")
    with pytest.raises(ValidationError):
        _scope(task_class="")


def test_every_stage_of_a_lab_search_emits_events_on_the_runtime_bus() -> None:
    bus = RuntimeEventBus(record_history=True)
    sink = RuntimeBusStageEventSink(
        bus=bus,
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    runner = AdasStageRunner(sink)
    for stage in AdasStage:
        outcome = runner.run_stage(stage, _scope(), input_refs=("ref-in",), work=_ok())
        assert outcome.proceeded and outcome.work_ran
    kinds = [event.event_kind for event in bus.history]
    for stage in AdasStage:
        assert f"platform.adaptive.agent_design.stage.{stage.value}.started" in kinds
        assert f"platform.adaptive.agent_design.stage.{stage.value}.completed" in kinds
    allowed = {"stage", "status", "event_id", "timestamp", "scope", "references", "reason_code"}
    for event in bus.history:
        assert set(event.payload) == allowed
        assert event.payload["scope"]["baseline_agent_id"] == "agent-base"
        assert event.payload["scope"]["task_class"] == "support"
        assert event.tenant_id == "tenant-a"
        assert all(isinstance(ref, str) for ref in event.payload["references"])


def test_stage_events_carry_input_and_output_references() -> None:
    sink = _Collect()
    AdasStageRunner(sink).run_stage(AdasStage.EVALUATION, _scope(), input_refs=("in-1",), work=_ok(("out-1",)))
    assert [e.status for e in sink.events] == [AdasStageStatus.STARTED, AdasStageStatus.COMPLETED]
    assert sink.events[0].references == ("in-1",)
    assert sink.events[1].references == ("in-1", "out-1")


def test_work_output_must_be_references_not_payloads() -> None:
    sink = _Collect()
    outcome = AdasStageRunner(sink).run_stage(AdasStage.EVALUATION, _scope(), work=_ok(("raw payload with spaces",)))
    assert outcome.verdict is AgentDesignHookVerdict.STOP
    assert outcome.reason_code == "stage_work_failed"
    assert sink.events[-1].status is AdasStageStatus.STOPPED


def test_emission_failure_fails_closed_before_work() -> None:
    class _Broken:
        def emit(self, event: AdasStageEvent) -> None:
            raise OSError("bus down")

    ran: list[int] = []

    def work() -> StageWorkResult:
        ran.append(1)
        return StageWorkResult(gate_passed=True)

    with pytest.raises(AdasStageEventError):
        AdasStageRunner(_Broken()).run_stage(AdasStage.DIAGNOSIS, _scope(), work=work)
    assert ran == []


# --- fail-closed hooks ------------------------------------------------------


def _reg(hook, *, mandatory: bool = True, stage: AdasStage = AdasStage.CANDIDATE_VALIDATION):
    return StageHookRegistration(name="h", stages=frozenset({stage}), hook=hook, mandatory=mandatory)


def _run(runner: AdasStageRunner, work=None, stage: AdasStage = AdasStage.CANDIDATE_VALIDATION):
    ran: list[int] = []

    def default() -> StageWorkResult:
        ran.append(1)
        return StageWorkResult(gate_passed=True)

    outcome = runner.run_stage(stage, _scope(), work=work or default)
    return outcome, ran


def test_failing_mandatory_hook_stops_the_stage_and_work_never_runs() -> None:
    def boom(_: HookInput) -> None:
        raise RuntimeError("secret detail")

    sink = _Collect()
    outcome, ran = _run(AdasStageRunner(sink, hooks=[_reg(boom)]))
    assert outcome.verdict is AgentDesignHookVerdict.STOP and outcome.reason_code == "hook_fault"
    assert ran == [] and not outcome.work_ran
    assert sink.events[-1].status is AdasStageStatus.STOPPED
    assert "secret" not in repr(sink.events) + repr(outcome)


def test_mandatory_hook_rejection_and_non_proceed_verdicts_stop() -> None:
    def reject(_: HookInput) -> None:
        raise AgentDesignHookRejection("policy_denied")

    outcome, ran = _run(AdasStageRunner(_Collect(), hooks=[_reg(reject)]))
    assert outcome.verdict is AgentDesignHookVerdict.REJECT and outcome.reason_code == "policy_denied"
    assert ran == []

    stopper = lambda _: StageHookResult(verdict=AgentDesignHookVerdict.STOP, reason_code="halt")  # noqa: E731
    outcome, ran = _run(AdasStageRunner(_Collect(), hooks=[_reg(stopper)]))
    assert outcome.verdict is AgentDesignHookVerdict.STOP and ran == []


def test_mandatory_hook_with_unsupported_answer_stops() -> None:
    outcome, ran = _run(AdasStageRunner(_Collect(), hooks=[_reg(lambda _: "yes")]))
    assert outcome.verdict is AgentDesignHookVerdict.STOP and ran == []


def test_missing_mandatory_hook_stops_the_stage() -> None:
    runner = AdasStageRunner(
        _Collect(),
        hooks=[_reg(lambda _: None, mandatory=False)],
        mandatory_stages=frozenset({AdasStage.CANDIDATE_VALIDATION}),
    )
    outcome, ran = _run(runner)
    assert outcome.reason_code == "mandatory_hook_missing" and ran == []
    other, ran_other = _run(runner, stage=AdasStage.DIAGNOSIS)
    assert other.proceeded and ran_other == [1]


def test_optional_hook_fault_is_recorded_but_does_not_stop() -> None:
    def boom(_: HookInput) -> None:
        raise RuntimeError("x")

    outcome, ran = _run(AdasStageRunner(_Collect(), hooks=[_reg(boom, mandatory=False)]))
    assert outcome.proceeded and ran == [1]
    assert outcome.failures[0].reason_code == "hook_fault" and not outcome.failures[0].mandatory


def test_hook_receives_a_copy_and_a_passing_mandatory_hook_proceeds() -> None:
    seen: list[HookInput] = []
    outcome, ran = _run(AdasStageRunner(_Collect(), hooks=[_reg(lambda i: seen.append(i))]))
    assert outcome.proceeded and ran == [1] and seen[0].scope.task_class == "support"


# --- human review / operator override ---------------------------------------


def _review_runner(decision, sink=None) -> AdasStageRunner:
    def review(_: HookInput) -> HumanReviewDecision:
        if isinstance(decision, Exception):
            raise decision
        return decision

    return AdasStageRunner(
        sink or _Collect(),
        review=review,
        review_stages=frozenset({AdasStage.SELECTION}),
    )


def test_review_approval_cannot_bypass_a_failed_gate() -> None:
    sink = _Collect()
    runner = _review_runner(HumanReviewDecision.APPROVE, sink)
    outcome = runner.run_stage(AdasStage.SELECTION, _scope(), work=lambda: StageWorkResult(gate_passed=False))
    assert outcome.verdict is AgentDesignHookVerdict.REJECT
    assert outcome.reason_code == "override_cannot_bypass_gate" and outcome.override_ignored
    assert sink.events[-1].status is AdasStageStatus.STOPPED


def test_review_cannot_skip_mandatory_hooks() -> None:
    runner = AdasStageRunner(
        _Collect(),
        hooks=[_reg(lambda _: StageHookResult(verdict=AgentDesignHookVerdict.REJECT), stage=AdasStage.SELECTION)],
        review=lambda _: HumanReviewDecision.APPROVE,
        review_stages=frozenset({AdasStage.SELECTION}),
    )
    outcome, ran = _run(runner, stage=AdasStage.SELECTION)
    assert not outcome.proceeded and ran == []


def test_review_reject_defer_and_fault_stop_a_passing_gate() -> None:
    work = lambda: StageWorkResult(gate_passed=True)  # noqa: E731
    reject = _review_runner(HumanReviewDecision.REJECT).run_stage(AdasStage.SELECTION, _scope(), work=work)
    assert reject.verdict is AgentDesignHookVerdict.REJECT
    defer = _review_runner(HumanReviewDecision.DEFER).run_stage(AdasStage.SELECTION, _scope(), work=work)
    assert defer.verdict is AgentDesignHookVerdict.STOP
    fault = _review_runner(RuntimeError("x")).run_stage(AdasStage.SELECTION, _scope(), work=work)
    assert fault.verdict is AgentDesignHookVerdict.STOP and fault.failures[0].reason_code == "review_fault"


def test_review_stage_without_a_review_hook_fails_closed() -> None:
    runner = AdasStageRunner(_Collect(), review_stages=frozenset({AdasStage.SELECTION}))
    outcome = runner.run_stage(AdasStage.SELECTION, _scope(), work=lambda: StageWorkResult(gate_passed=True))
    assert outcome.reason_code == "review_hook_missing" and not outcome.proceeded


def test_review_approval_lets_a_passing_gate_complete() -> None:
    sink = _Collect()
    outcome = _review_runner(HumanReviewDecision.APPROVE, sink).run_stage(
        AdasStage.SELECTION, _scope(), work=lambda: StageWorkResult(gate_passed=True)
    )
    assert outcome.proceeded and sink.events[-1].status is AdasStageStatus.COMPLETED


def test_failed_gate_without_review_is_rejected_and_archived_as_stopped() -> None:
    sink = _Collect()
    outcome = AdasStageRunner(sink).run_stage(
        AdasStage.EVALUATION, _scope(), work=lambda: StageWorkResult(gate_passed=False)
    )
    assert outcome.reason_code == "gate_failed" and not outcome.override_ignored
    assert sink.events[-1].reason_code == "gate_failed"
