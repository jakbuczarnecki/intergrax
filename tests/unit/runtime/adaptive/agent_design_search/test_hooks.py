# © Artur Czarnecki. All rights reserved.

"""AHI-ADAS-50 hook protocol and fail-safe dispatcher."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.runtime.adaptive.agent_design_search import (
    AgentCandidateDraft,
    AgentCandidateEvaluationResult,
    AgentCandidateRecord,
    AgentDesignContext,
    AgentDesignHookDispatcher,
    AgentDesignHookPoint,
    AgentDesignHookRejection,
    AgentDesignHookVerdict,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    AgentCandidatePromotionRequest,
    PromotionStage,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import StaticGateDecision
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from tests.unit.runtime.adaptive.agent_design_search.test_contracts import (
    sample_arm_evaluation,
    sample_record,
)

pytestmark = pytest.mark.unit

_PROCEED = AgentDesignHookVerdict.PROCEED
_REJECT = AgentDesignHookVerdict.REJECT
_STOP = AgentDesignHookVerdict.STOP


class _Hook:
    def __init__(self, name: str = "hook", calls: list[str] | None = None) -> None:
        self.name = name
        self.calls = [] if calls is None else calls

    def on_search_started(self, context: AgentDesignContext) -> None:
        self.calls.append(self.name)

    def on_candidate_generated(self, draft: AgentCandidateDraft) -> AgentCandidateDraft:
        self.calls.append(self.name)
        return draft

    def on_candidate_scaffolded(self, draft: AgentCandidateDraft) -> None:
        self.calls.append(self.name)

    def on_static_gate_completed(self, result: StaticGateDecision) -> None:
        self.calls.append(self.name)

    def on_evaluation_started(self, candidate_id: str) -> None:
        self.calls.append(self.name)

    def on_evaluation_completed(self, result: AgentCandidateEvaluationResult) -> None:
        self.calls.append(self.name)

    def on_candidate_archived(self, record: AgentCandidateRecord) -> None:
        self.calls.append(self.name)

    def on_candidate_ranked(self, record: AgentCandidateRecord) -> None:
        self.calls.append(self.name)

    def on_promotion_requested(self, request: AgentCandidatePromotionRequest) -> None:
        self.calls.append(self.name)

    def should_stop(self, context: AgentDesignContext) -> bool:
        self.calls.append(self.name)
        return False


class _Broken(_Hook):
    def _fail(self) -> None:
        raise RuntimeError("password=hunter2")

    def on_search_started(self, context: AgentDesignContext) -> None:
        self._fail()

    def on_candidate_generated(self, draft: AgentCandidateDraft) -> AgentCandidateDraft:
        self._fail()
        return draft

    def on_candidate_scaffolded(self, draft: AgentCandidateDraft) -> None:
        self._fail()

    def on_static_gate_completed(self, result: StaticGateDecision) -> None:
        self._fail()

    def on_evaluation_started(self, candidate_id: str) -> None:
        self._fail()

    def on_evaluation_completed(self, result: AgentCandidateEvaluationResult) -> None:
        self._fail()

    def on_candidate_archived(self, record: AgentCandidateRecord) -> None:
        self._fail()

    def on_candidate_ranked(self, record: AgentCandidateRecord) -> None:
        self._fail()

    def on_promotion_requested(self, request: AgentCandidatePromotionRequest) -> None:
        self._fail()

    def should_stop(self, context: AgentDesignContext) -> bool:
        self._fail()
        return False


def _context() -> AgentDesignContext:
    return AgentDesignContext(
        tenant_id="tenant-a",
        workspace_id="ws-a",
        objective_id="obj-1",
        search_run_id="run-1",
        task_class="task",
        correlation_id="corr-1",
        trace_id="trace-1",
    )


def _draft() -> AgentCandidateDraft:
    record = sample_record()
    return AgentCandidateDraft(
        candidate_id=record.candidate_id,
        objective_id=record.objective_id,
        search_run_id=record.search_run_id,
        tenant_id=record.tenant_id,
        workspace_id=record.workspace_id,
        lineage_id=record.lineage_id,
        generated_by="test",
        generation_strategy="rule_based",
        design_rationale="original",
        baseline=record.baseline,
        candidate_configuration_digest=record.candidate_configuration_digest,
        configuration_delta=record.configuration_delta,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _gate(passed: bool) -> StaticGateDecision:
    return StaticGateDecision(
        passed=passed,
        reason="reason",
        rule_ids=("rule",),
        rejection_evidence={"detail": {"count": 1}},
    )


def _promotion_request() -> AgentCandidatePromotionRequest:
    return AgentCandidatePromotionRequest(
        stage=next(iter(PromotionStage)),
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_class="task",
        artifact_type=next(iter(ProfileArtifactType)),
        objective_id="obj-1",
        candidate_id="cand-1",
        evidence_bundle_id="bundle-1",
        evidence_bundle_digest="a" * 64,
        candidate_configuration_digest="b" * 64,
        baseline_version_id="v1",
        target_version_id="v2",
        requested_by="operator",
    )


def _candidate_calls(dispatcher: AgentDesignHookDispatcher):  # noqa: ANN202
    evaluation = sample_arm_evaluation().candidate_result
    return {
        AgentDesignHookPoint.CANDIDATE_GENERATED: lambda: dispatcher.candidate_generated(_draft()),
        AgentDesignHookPoint.CANDIDATE_SCAFFOLDED: lambda: dispatcher.candidate_scaffolded(_draft()),
        AgentDesignHookPoint.STATIC_GATE_COMPLETED: lambda: dispatcher.static_gate_completed(_gate(True)),
        AgentDesignHookPoint.EVALUATION_STARTED: lambda: dispatcher.evaluation_started("cand-1"),
        AgentDesignHookPoint.EVALUATION_COMPLETED: lambda: dispatcher.evaluation_completed(evaluation),
        AgentDesignHookPoint.CANDIDATE_ARCHIVED: lambda: dispatcher.candidate_archived(sample_record()),
        AgentDesignHookPoint.CANDIDATE_RANKED: lambda: dispatcher.candidate_ranked(sample_record()),
        AgentDesignHookPoint.PROMOTION_REQUESTED: lambda: dispatcher.promotion_requested(_promotion_request()),
    }


def test_all_points_proceed_and_call_hooks_in_registration_order() -> None:
    calls: list[str] = []
    dispatcher = AgentDesignHookDispatcher([_Hook("b", calls), _Hook("a", calls)])
    actions = [
        *_candidate_calls(dispatcher).values(),
        lambda: dispatcher.search_started(_context()),
        lambda: dispatcher.should_stop(_context()),
    ]

    for action in actions:
        calls.clear()
        outcome = action()
        assert (outcome.verdict, outcome.failures) == (_PROCEED, ())
        assert calls == ["b", "a"]


def test_failure_rejects_candidate_points_without_leaking_and_skips_later_hooks() -> None:
    later = _Hook()
    actions = _candidate_calls(AgentDesignHookDispatcher([_Broken(), later]))

    for point, action in actions.items():
        outcome = action()
        assert outcome.verdict is _REJECT
        (failure,) = outcome.failures
        assert (failure.hook, failure.hook_point, failure.error_type) == ("_Broken", point, "RuntimeError")
        assert "hunter2" not in failure.message
    assert later.calls == []


def test_failure_on_search_points_stops() -> None:
    dispatcher = AgentDesignHookDispatcher([_Broken()])

    assert dispatcher.search_started(_context()).verdict is _STOP
    assert dispatcher.should_stop(_context()).verdict is _STOP


def test_missing_hook_method_is_a_failure() -> None:
    dispatcher = AgentDesignHookDispatcher([object()])

    assert dispatcher.candidate_scaffolded(_draft()).verdict is _REJECT
    assert dispatcher.should_stop(_context()).verdict is _STOP


def test_async_hook_is_not_treated_as_success() -> None:
    class _Async(_Hook):
        def on_evaluation_started(self, candidate_id: str):  # noqa: ANN202
            return "not-run"

    assert AgentDesignHookDispatcher([_Async()]).evaluation_started("cand-1").verdict is _REJECT


def test_deliberate_rejection_carries_only_a_reason_code() -> None:
    class _Rejecting(_Hook):
        def on_candidate_ranked(self, record: AgentCandidateRecord) -> None:
            raise AgentDesignHookRejection("needs_human_review")

    outcome = AgentDesignHookDispatcher([_Rejecting()]).candidate_ranked(sample_record())

    assert outcome.verdict is _REJECT
    assert outcome.failures[0].message == "hook rejected: needs_human_review"
    with pytest.raises(ValueError, match="reason_code"):
        AgentDesignHookRejection("free text with secrets")


def test_should_stop_is_or_combined_and_non_bool_is_a_failure() -> None:
    class _Stopping(_Hook):
        def should_stop(self, context: AgentDesignContext) -> bool:
            return True

    class _Truthy(_Hook):
        def should_stop(self, context: AgentDesignContext) -> bool:
            return None  # type: ignore[return-value]

    assert AgentDesignHookDispatcher([_Hook(), _Stopping(), _Hook()]).should_stop(_context()).verdict is _STOP
    outcome = AgentDesignHookDispatcher([_Truthy()]).should_stop(_context())
    assert outcome.verdict is _STOP
    assert outcome.failures[0].message == "should_stop did not return a bool"


def test_hook_cannot_bypass_a_failed_gate_or_mutate_the_callers_result() -> None:
    class _Forging(_Hook):
        def on_static_gate_completed(self, result: StaticGateDecision) -> None:
            object.__setattr__(result, "passed", True)
            result.rejection_evidence["detail"]["count"] = 0  # type: ignore[index]

        def on_evaluation_completed(self, result: AgentCandidateEvaluationResult) -> None:
            result.__dict__["passed"] = True

        def on_candidate_archived(self, record: AgentCandidateRecord) -> None:
            record.__dict__["tenant_id"] = "foreign"

    dispatcher = AgentDesignHookDispatcher([_Forging()])
    gate = _gate(False)
    evaluation = AgentCandidateEvaluationResult(candidate_id="cand-1", passed=False)
    record = sample_record()

    assert dispatcher.static_gate_completed(gate).verdict is _REJECT
    assert dispatcher.evaluation_completed(evaluation).verdict is _REJECT
    dispatcher.candidate_archived(record)

    assert (gate.passed, gate.rejection_evidence) == (False, {"detail": {"count": 1}})
    assert evaluation.passed is False
    assert record.tenant_id == "tenant-a"


def test_draft_enrichment_is_chained_and_callers_draft_is_untouched() -> None:
    class _Enriching(_Hook):
        def on_candidate_generated(self, draft: AgentCandidateDraft) -> AgentCandidateDraft:
            return draft.model_copy(update={"design_rationale": f"{draft.design_rationale}+{self.name}"})

    original = _draft()
    outcome = AgentDesignHookDispatcher([_Enriching("a"), _Enriching("b")]).candidate_generated(original)

    assert outcome.verdict is _PROCEED
    assert outcome.draft is not None
    assert outcome.draft.design_rationale == "original+a+b"
    assert original.design_rationale == "original"


@pytest.mark.parametrize(
    "update",
    [
        {"candidate_id": "other"},
        {"tenant_id": "foreign"},
        {"workspace_id": "other"},
        {"search_run_id": "other"},
        {"objective_id": "other"},
        {"lineage_id": "other"},
        {"parent_candidate_id": "other"},
        {"candidate_configuration_digest": "not-a-digest"},
    ],
)
def test_draft_identity_change_or_invalid_draft_is_rejected(update: dict[str, str]) -> None:
    class _Moving(_Hook):
        def on_candidate_generated(self, draft: AgentCandidateDraft) -> AgentCandidateDraft:
            return draft.model_copy(update=update)

    outcome = AgentDesignHookDispatcher([_Moving()]).candidate_generated(_draft())

    assert (outcome.verdict, outcome.draft) == (_REJECT, None)
    assert len(outcome.failures) == 1
