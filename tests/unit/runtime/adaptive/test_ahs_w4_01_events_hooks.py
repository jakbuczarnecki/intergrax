# © Artur Czarnecki. All rights reserved.

"""AHS-W4-01: experience identity, stage lifecycle events, fail-closed hook dispatch."""

from __future__ import annotations

import asyncio
import types
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest import mock

import pytest
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search import search_controller as search_controller_module
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasChangeScope,
    evidence_bundle_id_for_candidate,
)
from intergrax.runtime.adaptive.agent_design_search.events import AgentDesignEvent, AgentDesignEventType
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    AdasExperienceReference,
    ExperienceDelta,
    ExperienceOutcome,
    derive_experience_reference,
)
from intergrax.runtime.adaptive.agent_design_search.experience_record import (
    AdasExperienceRecord,
    ExperienceRecordError,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasExperimentBridge
from intergrax.runtime.adaptive.agent_design_search.hooks import (
    AgentDesignContext,
    AgentDesignHookDispatcher,
    AgentDesignHookPoint,
    AgentDesignHookRejection,
    AgentDesignHookVerdict,
    HumanReviewDecision,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import (
    STAGE_PHASE,
    AdasStage,
    AdasStageEventError,
    AdasStageRunner,
    RuntimeBusStageEventSink,
    StageWorkResult,
    stage_event_type,
)
from intergrax.runtime.adaptive.agent_design_search.stage_records import InMemoryAdasStageRecordStore
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedVariantStrategy
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.utils import attribute_access
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import lab_admission, lab_evaluator
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import (
    AdasLabBudgetLedger,
    FinalResponseLabRootPort,
    sample_w1_objective,
    seed_baseline_profile,
)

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


# --- stage events and fail-closed hooks ----------------------------------------


def _ctx() -> AgentDesignContext:
    return AgentDesignContext(
        tenant_id="tenant-a",
        workspace_id="ws-1",
        objective_id="obj-1",
        search_run_id="run-1",
        task_class="support",
        correlation_id="corr-1",
        trace_id="trace-1",
    )


class _Collect:
    def __init__(self) -> None:
        self.events: list[AgentDesignEvent] = []

    def emit(self, event: AgentDesignEvent) -> None:
        self.events.append(event)


class _StageHook:
    """Mandatory stage hook: records what it saw, optionally refuses or faults."""

    def __init__(self, *, reject: str | None = None, fault: bool = False, bad_answer: bool = False) -> None:
        self.reject, self.fault, self.bad_answer = reject, fault, bad_answer
        self.seen: list[tuple[str, AgentDesignContext, tuple[str, ...]]] = []

    def on_stage(self, stage: str, context: AgentDesignContext, references: tuple[str, ...]):  # noqa: ANN201
        self.seen.append((stage, context, references))
        if self.fault:
            raise RuntimeError("secret detail")
        if self.reject:
            raise AgentDesignHookRejection(self.reject)
        return "yes" if self.bad_answer else None


class _Reviewer:
    def __init__(self, decision: object) -> None:
        self.decision = decision

    def review_stage(self, stage: str, context: AgentDesignContext, references: tuple[str, ...]):  # noqa: ANN201
        if isinstance(self.decision, Exception):
            raise self.decision
        return self.decision


def _runner(sink=None, hooks=(), **options) -> tuple[AdasStageRunner, _Collect]:  # noqa: ANN001, ANN003
    sink = sink or _Collect()
    dispatcher = AgentDesignHookDispatcher(list(hooks), **options)
    runner = AdasStageRunner(
        sink, dispatcher, records=InMemoryAdasStageRecordStore(), baseline_agent_id="agent-base", actor="lab"
    )
    return runner, sink


def _work(ran: list[int], *, passed: bool = True, refs: tuple[str, ...] = ("ref-out",)):  # noqa: ANN202
    def work() -> StageWorkResult:
        ran.append(1)
        return StageWorkResult(gate_passed=passed, output_refs=refs)

    return work


def test_stage_events_use_the_existing_catalogue_and_carry_references_only() -> None:
    runner, sink = _runner()
    ran: list[int] = []
    outcome = runner.run_stage(AdasStage.EVALUATION, _ctx(), input_refs=("in-1",), work=_work(ran))
    assert outcome.proceeded and ran == [1]
    assert [e.event_type for e in sink.events] == [
        AgentDesignEventType.STAGE_EVALUATION_STARTED,
        AgentDesignEventType.STAGE_EVALUATION_COMPLETED,
    ]
    assert [e.references for e in sink.events] == [("in-1",), ("in-1", "ref-out")]
    assert {"baseline_agent_id", "task_class"} <= set(AgentDesignEvent.model_fields)
    assert all((e.baseline_agent_id, e.task_class) == ("agent-base", "support") for e in sink.events)
    assert "payload" not in AgentDesignEvent.model_fields


def test_each_stage_maps_to_three_catalogue_members_and_a_phase() -> None:
    for stage in AdasStage:
        assert stage in STAGE_PHASE
        for status in ("started", "completed", "stopped"):
            assert stage_event_type(stage, status).value == f"agent_design.stage.{stage.value}.{status}"
    assert len({STAGE_PHASE[stage] for stage in AdasStage}) > 5


def test_work_output_must_be_references_not_payloads() -> None:
    runner, sink = _runner()
    outcome = runner.run_stage(
        AdasStage.EVALUATION, _ctx(), work=lambda: StageWorkResult(True, ("raw payload with spaces",))
    )
    assert outcome.verdict is AgentDesignHookVerdict.STOP and outcome.reason_code == "stage_work_failed"
    assert sink.events[-1].event_type is AgentDesignEventType.STAGE_EVALUATION_STOPPED
    assert sink.events[-1].references == ()


def test_work_exception_stops_the_stage_without_leaking_text() -> None:
    def boom() -> StageWorkResult:
        raise RuntimeError("secret detail")

    runner, sink = _runner()
    outcome = runner.run_stage(AdasStage.DIAGNOSIS, _ctx(), work=boom)
    assert outcome.reason_code == "stage_work_failed"
    assert "secret" not in repr(sink.events) + repr(outcome)


def test_invalid_input_reference_fails_closed_before_work() -> None:
    runner, _ = _runner()
    ran: list[int] = []
    with pytest.raises(AdasStageEventError):
        runner.run_stage(AdasStage.DIAGNOSIS, _ctx(), input_refs=("free text",), work=_work(ran))
    assert ran == []


def test_emission_failure_fails_closed_before_work() -> None:
    class _Broken:
        def emit(self, event: AgentDesignEvent) -> None:
            raise OSError("bus down")

    runner, _ = _runner(_Broken())
    ran: list[int] = []
    with pytest.raises(AdasStageEventError):
        runner.run_stage(AdasStage.DIAGNOSIS, _ctx(), work=_work(ran))
    assert ran == []


def test_invalid_reason_still_emits_stopped_with_a_safe_code_and_raises_the_domain_error() -> None:
    runner, sink = _runner()
    with pytest.raises(AdasStageEventError):
        runner.skip_stage(AdasStage.PROMOTION, _ctx(), reason_code="Free text reason!")
    assert sink.events[-1].event_type is AgentDesignEventType.STAGE_PROMOTION_STOPPED
    assert sink.events[-1].reason_code == "invalid_reason_code"


def test_skip_stage_records_a_bounded_stopped_event() -> None:
    runner, sink = _runner()
    outcome = runner.skip_stage(AdasStage.PROMOTION, _ctx(), reason_code="lab_no_promotion")
    assert not outcome.proceeded and not outcome.work_ran
    assert [e.reason_code for e in sink.events] == [None, "lab_no_promotion"]


def test_failing_mandatory_hook_stops_the_stage_and_work_never_runs() -> None:
    runner, sink = _runner(hooks=[_StageHook(fault=True)])
    ran: list[int] = []
    outcome = runner.run_stage(AdasStage.CANDIDATE_VALIDATION, _ctx(), work=_work(ran))
    assert outcome.verdict is AgentDesignHookVerdict.STOP and outcome.reason_code == "hook_fault"
    assert ran == [] and not outcome.work_ran
    assert outcome.failures[0].hook_point is AgentDesignHookPoint.STAGE
    assert sink.events[-1].event_type is AgentDesignEventType.STAGE_CANDIDATE_VALIDATION_STOPPED
    assert "secret" not in repr(sink.events) + repr(outcome)


@pytest.mark.parametrize(
    ("hook", "reason"),
    [
        (_StageHook(reject="policy_denied"), "policy_denied"),
        (_StageHook(bad_answer=True), "hook_contract_violation"),
    ],
)
def test_mandatory_hook_rejection_and_bad_answer_stop(hook: _StageHook, reason: str) -> None:
    runner, _ = _runner(hooks=[hook])
    ran: list[int] = []
    outcome = runner.run_stage(AdasStage.CANDIDATE_VALIDATION, _ctx(), work=_work(ran))
    assert not outcome.proceeded and outcome.reason_code == reason and ran == []


def test_missing_mandatory_hook_stops_only_the_mandatory_stage() -> None:
    runner, _ = _runner(mandatory_stages=frozenset({AdasStage.CANDIDATE_VALIDATION.value}))
    ran: list[int] = []
    stopped = runner.run_stage(AdasStage.CANDIDATE_VALIDATION, _ctx(), work=_work(ran))
    assert stopped.reason_code == "mandatory_hook_missing" and ran == []
    other = runner.run_stage(AdasStage.DIAGNOSIS, _ctx(), work=_work(ran))
    assert other.proceeded and ran == [1]


def test_advisory_hook_fault_is_recorded_but_does_not_stop() -> None:
    dispatcher = AgentDesignHookDispatcher([], advisory_hooks=[_StageHook(fault=True)])
    outcome = dispatcher.stage_started("diagnosis", _ctx(), ())
    assert outcome.verdict is AgentDesignHookVerdict.PROCEED and outcome.failures[0].reason_code == "hook_fault"


def test_hook_receives_a_copy_of_the_context_and_the_references() -> None:
    hook = _StageHook()
    runner, _ = _runner(hooks=[hook])
    context = _ctx()
    runner.run_stage(AdasStage.DIAGNOSIS, context, input_refs=("in-1",), work=_work([]))
    stage, seen, refs = hook.seen[0]
    assert stage == "diagnosis" and refs == ("in-1",)
    assert seen == context and seen is not context


def test_existing_hooks_without_stage_points_are_unaffected() -> None:
    class _Plain:
        def should_stop(self, context: AgentDesignContext) -> bool:
            return False

    runner, _ = _runner(hooks=[_Plain()])
    assert runner.run_stage(AdasStage.DIAGNOSIS, _ctx(), work=_work([])).proceeded


def test_review_approval_cannot_bypass_a_failed_gate() -> None:
    runner, sink = _runner(hooks=[_Reviewer(HumanReviewDecision.APPROVE)])
    outcome = runner.run_stage(AdasStage.SELECTION, _ctx(), work=_work([], passed=False))
    assert outcome.verdict is AgentDesignHookVerdict.REJECT
    assert outcome.reason_code == "override_cannot_bypass_gate" and outcome.override_ignored
    assert sink.events[-1].event_type is AgentDesignEventType.STAGE_SELECTION_STOPPED


def test_review_cannot_skip_mandatory_hooks() -> None:
    runner, _ = _runner(hooks=[_StageHook(reject="policy_denied"), _Reviewer(HumanReviewDecision.APPROVE)])
    ran: list[int] = []
    outcome = runner.run_stage(AdasStage.SELECTION, _ctx(), work=_work(ran))
    assert not outcome.proceeded and ran == []


@pytest.mark.parametrize(
    ("decision", "verdict", "reason"),
    [
        (HumanReviewDecision.REJECT, AgentDesignHookVerdict.REJECT, "review_reject"),
        (HumanReviewDecision.DEFER, AgentDesignHookVerdict.STOP, "review_defer"),
        (RuntimeError("x"), AgentDesignHookVerdict.STOP, "hook_fault"),
        ("approve-ish", AgentDesignHookVerdict.STOP, "hook_fault"),
    ],
)
def test_review_reject_defer_fault_and_garbage_stop_a_passing_gate(decision, verdict, reason) -> None:  # noqa: ANN001
    runner, _ = _runner(hooks=[_Reviewer(decision)])
    outcome = runner.run_stage(AdasStage.SELECTION, _ctx(), work=_work([]))
    assert (outcome.verdict, outcome.reason_code) == (verdict, reason)


def test_review_stage_without_a_reviewer_fails_closed() -> None:
    runner, _ = _runner(review_stages=frozenset({"selection"}))
    outcome = runner.run_stage(AdasStage.SELECTION, _ctx(), work=_work([]))
    assert outcome.reason_code == "review_hook_missing" and not outcome.proceeded


def test_review_approval_lets_a_passing_gate_complete() -> None:
    runner, sink = _runner(hooks=[_Reviewer(HumanReviewDecision.APPROVE)])
    outcome = runner.run_stage(AdasStage.SELECTION, _ctx(), work=_work([]))
    assert outcome.proceeded
    assert sink.events[-1].event_type is AgentDesignEventType.STAGE_SELECTION_COMPLETED


def test_failed_gate_without_review_is_rejected_and_emitted_as_stopped() -> None:
    runner, sink = _runner()
    outcome = runner.run_stage(AdasStage.EVALUATION, _ctx(), work=_work([], passed=False))
    assert outcome.reason_code == "gate_failed" and not outcome.override_ignored
    assert sink.events[-1].reason_code == "gate_failed"


# --- a real LAB search --------------------------------------------------------

_SIXTEEN_STAGES = [
    "baseline_resolution",
    "experience_retrieval",
    "baseline_execution",
    "diagnosis",
    "candidate_proposal",
    "candidate_validation",
    "experimental_execution",
    "evaluation",
    "composition",
    "composite_reevaluation",
    "selection",
    "evidence_archival",
    "experience_qualification",
    "experience_publication",
    "promotion",
    "verification_and_rollback",
]
_NOT_IN_LAB_SEARCH = {
    "experience_retrieval": "lab_retrieval_not_wired",
    "experience_publication": "lab_no_memory_write",
    "diagnosis": "lab_diagnosis_not_in_w1",
    "composition": "lab_not_in_w1_search",
    "composite_reevaluation": "lab_not_in_w1_search",
    "promotion": "lab_no_promotion",
    "verification_and_rollback": "lab_no_promotion",
}


class _Tap:
    """Delegates to the real component; wrapped methods run as stages of the runner."""

    def __init__(self, inner: object, wraps: dict[str, Any]) -> None:
        self._inner, self._wraps = inner, wraps

    def __getattr__(self, name: str):  # noqa: ANN204
        attr = attribute_access.optional(self._inner, name)
        wrap = self._wraps.get(name)
        if wrap is None:
            return attr
        return lambda *args, **kwargs: wrap(attr, *args, **kwargs)


class _LabState:
    """Stage-event context taken from the search under test, and its candidate once one exists."""

    ctx: AgentDesignContext | None = None
    candidate_id: str | None = None


_PINNED_RUN_UUID = uuid.UUID("0123456789abcdef0123456789abcdef")
_PINNED_RUN_ID = "run_" + _PINNED_RUN_UUID.hex[:24]


def _staged(state, runner, stage, refs, call, *, passed=lambda r: True, out=lambda r: ()):  # noqa: ANN001, ANN202
    box: list[object] = []

    def work() -> StageWorkResult:
        box.append(call())
        return StageWorkResult(gate_passed=passed(box[0]), output_refs=tuple(out(box[0])))

    outcome = runner.run_stage(stage, state.ctx, input_refs=refs, candidate_id=state.candidate_id, work=work)
    assert outcome.proceeded, (stage, outcome)
    return box[0]


async def _lab_search(runner: AdasStageRunner, state: _LabState):  # noqa: ANN202
    versions = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(versions)
    objective = sample_w1_objective(baseline=baseline)
    state.ctx = AgentDesignContext(
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        objective_id=objective.objective_id,
        search_run_id=_PINNED_RUN_ID,
        task_class=objective.task_class,
        correlation_id="corr-lab",
        trace_id="trace-lab",
    )
    archive = InMemoryAgentDesignArchive()
    inner_port = FinalResponseLabRootPort()

    class _TapPort:
        async def execute_root(self, request):  # noqa: ANN001, ANN202
            stage = AdasStage.BASELINE_EXECUTION if request.label == "baseline" else AdasStage.EXPERIMENTAL_EXECUTION
            box: list[object] = []

            async def work() -> StageWorkResult:
                outcome = await inner_port.execute_root(request)
                box.append(outcome)
                return StageWorkResult(outcome.succeeded, (outcome.execution_id,))

            result = await runner.arun_stage(
                stage, state.ctx, input_refs=(request.search_run_id,), candidate_id=state.candidate_id, work=work
            )
            assert result.proceeded
            return box[0]

    def propose(call, **kwargs):  # noqa: ANN001, ANN202
        def draft_of(r):  # noqa: ANN001, ANN202
            return attribute_access.optional(r, "draft", r)

        proposed = _staged(
            state,
            runner,
            AdasStage.CANDIDATE_PROPOSAL,
            (objective.objective_id,),
            lambda: call(**kwargs),
            out=lambda r: (draft_of(r).candidate_id,) if draft_of(r) is not None else (),
        )
        if draft_of(proposed) is not None:
            state.candidate_id = draft_of(proposed).candidate_id
        return proposed

    strategy = _Tap(RuleBasedVariantStrategy(), {"propose": propose, "propose_explained": propose})
    gate = _Tap(
        AgentStaticGate(versions),
        {
            "validate_baseline_binding": lambda call, base, **kw: _staged(
                state,
                runner,
                AdasStage.BASELINE_RESOLUTION,
                (base.baseline_version_id,),
                lambda: call(base, **kw),
                passed=lambda r: r.passed,
            ),
            "validate_candidate": lambda call, draft, **kw: _staged(
                state,
                runner,
                AdasStage.CANDIDATE_VALIDATION,
                (draft.candidate_id,),
                lambda: call(draft, **kw),
                passed=lambda r: r.passed,
            ),
        },
    )
    evaluator = _Tap(
        lab_evaluator(),
        {
            "evaluate": lambda call, **kw: _staged(
                state, runner, AdasStage.EVALUATION, (kw["candidate_id"],), lambda: call(**kw)
            ),
            "select": lambda call, **kw: _staged(
                state, runner, AdasStage.SELECTION, (kw["objective"].objective_id,), lambda: call(**kw)
            ),
        },
    )
    controller = AgentDesignSearchController(
        production_mode=False,
        archive=archive,
        static_gate=gate,
        strategy=strategy,
        experiment_bridge=AdasExperimentBridge(_TapPort()),
        evaluator=evaluator,
        policy=AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger()),
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        admission_context=lab_admission(),
    )
    return objective, archive, await controller.run(objective)


def test_every_stage_of_a_real_lab_search_emits_its_event_with_references_only() -> None:
    bus = RuntimeEventBus(record_history=True)
    sink = RuntimeBusStageEventSink(
        bus=bus,
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    runner, _ = _runner(sink)

    state = _LabState()
    fake_uuid = types.SimpleNamespace(uuid4=lambda: _PINNED_RUN_UUID)
    with mock.patch.object(search_controller_module, "uuid", fake_uuid):
        objective, archive, run = asyncio.run(_lab_search(runner, state))
    assert run.search_run_id == _PINNED_RUN_ID
    assert run.selection_outcome is not None
    (candidate_id,) = run.generated_candidate_ids
    scope = {"tenant_id": objective.tenant_id, "workspace_id": objective.workspace_id}

    _staged(
        state,
        runner,
        AdasStage.EVIDENCE_ARCHIVAL,
        (candidate_id,),
        lambda: archive.get_sealed_evidence_bundle(evidence_bundle_id_for_candidate(candidate_id), **scope),
        passed=lambda bundle: bundle is not None and bundle.sealed,
        out=lambda bundle: (bundle.bundle_id,),
    )
    reference = _staged(
        state,
        runner,
        AdasStage.EXPERIENCE_QUALIFICATION,
        (candidate_id,),
        lambda: derive_experience_reference(
            archive, candidate_id=candidate_id, **scope, task_class=objective.task_class, domain="lab"
        ),
        out=lambda ref: (ref.experience_id,),
    )
    record = _record(reference, fresh_until=reference.observed_at + timedelta(days=30))
    assert record.experience_id == reference.experience_id
    runner.skip_stage(
        AdasStage.EXPERIENCE_PUBLICATION,
        state.ctx,
        reason_code="lab_no_memory_write",
        candidate_id=candidate_id,
        input_refs=(record.experience_id,),
    )
    for name, reason in _NOT_IN_LAB_SEARCH.items():
        runner.skip_stage(AdasStage(name), state.ctx, reason_code=reason, candidate_id=candidate_id)

    def kind(event: Any) -> tuple[str, str]:
        parts = event.event_kind.split(".")
        return parts[-2], parts[-1]

    started = {stage for stage, status in map(kind, bus.history) if status == "started"}
    completed = {stage for stage, status in map(kind, bus.history) if status == "completed"}
    stopped = {
        event.event_kind.split(".")[-2]: event.payload["reason_code"]
        for event in bus.history
        if kind(event)[1] == "stopped"
    }
    assert len(_SIXTEEN_STAGES) == 16
    assert started == set(_SIXTEEN_STAGES)
    assert completed == set(_SIXTEEN_STAGES) - set(_NOT_IN_LAB_SEARCH)
    assert stopped == _NOT_IN_LAB_SEARCH

    assert state.ctx is not None and state.ctx.workspace_id == objective.workspace_id == run.workspace_id
    allowed = set(AgentDesignEvent.model_fields)
    for event in bus.history:
        assert set(event.payload) == allowed
        payload = event.payload
        assert payload["baseline_agent_id"] == "agent-base"
        assert payload["task_class"] == objective.task_class
        assert payload["objective_id"] == objective.objective_id
        assert payload["search_run_id"] == run.search_run_id == _PINNED_RUN_ID
        assert event.tenant_id == objective.tenant_id
        assert all(isinstance(ref, str) and " " not in ref for ref in event.payload["references"])
    phases = {event.event_kind: event.phase for event in bus.history}
    assert (
        phases["platform.adaptive.agent_design.stage.baseline_execution.started"]
        != phases["platform.adaptive.agent_design.stage.evidence_archival.started"]
    )
    by_kind = {event.event_kind.split("agent_design.stage.")[1]: event for event in bus.history}
    assert by_kind["baseline_resolution.started"].payload["candidate_id"] is None
    for key in (
        "candidate_validation.started",
        "evaluation.completed",
        "selection.completed",
        "evidence_archival.started",
    ):
        assert by_kind[key].payload["candidate_id"] == candidate_id, key


def test_stage_only_hook_does_not_break_the_existing_dispatcher_points() -> None:
    hook = _StageHook()
    dispatcher = AgentDesignHookDispatcher([hook])
    context = _ctx()
    assert dispatcher.search_started(context).verdict is AgentDesignHookVerdict.PROCEED
    assert dispatcher.should_stop(context).verdict is AgentDesignHookVerdict.PROCEED
    assert dispatcher.stage_started("diagnosis", context, ()).verdict is AgentDesignHookVerdict.PROCEED
    assert [seen[0] for seen in hook.seen] == ["diagnosis"]


def test_legacy_hook_missing_an_existing_point_still_fails_closed() -> None:
    class _Half:
        def should_stop(self, context: AgentDesignContext) -> bool:
            return False

    outcome = AgentDesignHookDispatcher([_Half()]).search_started(_ctx())
    assert outcome.verdict is AgentDesignHookVerdict.STOP


@pytest.mark.parametrize(
    "bad",
    [
        {"reference": "not-a-reference"},
        {"strategy_id": 7},
        {"deletion_requirement": None},
        {"fresh_until": "2027-01-01"},
        {"provenance_refs": ["bundle-1"]},
        {"retention_days": True},
    ],
)
def test_record_wrong_types_raise_the_domain_error(bad: dict[str, object]) -> None:
    with pytest.raises(ExperienceRecordError):
        _record(**bad)
