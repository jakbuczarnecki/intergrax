# © Artur Czarnecki. All rights reserved.

"""IIS-W2-04: goal progress and completion are projected from verification records only."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    GoalCriterionId,
    GoalRevisionRef,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.agent_execution_result import AgentExecutionStatus
from intergrax.contracts.decision_identity import (
    DecisionExecutionLineage,
    DecisionIdentity,
    DecisionVersion,
    mint_decision_id,
)
from intergrax.contracts.decision_record import DecisionProposalRef, decision_lineage_ref
from intergrax.contracts.decision_verification import (
    VerificationDisposition,
    VerificationResult,
    VerificationStageKind,
    VerificationStageOutcome,
    validate_verification_finding_code,
    validate_verification_requirement_code,
    verification_challenge,
    verification_finding,
    verification_result,
    verification_stage_record,
)
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id
from intergrax.contracts.task_metadata_keys import TaskResultMetadataKey
from intergrax.contracts.validation import ValidationResult
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.execution.attempt_lifecycle import (
    AttemptLifecycleService,
    InMemoryAttemptLifecycleStore,
)
from intergrax.runtime.execution.execution_terminal import (
    ExecutionTerminalService,
    InMemoryExecutionTerminalStore,
)
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph, ExecutionNode
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.orchestration.goal_completion import (
    GOAL_COMPLETION_METADATA_KEY,
    CriterionStatus,
    EvidenceRefusal,
    GoalCompletionVerdict,
    GoalProjectionBindingError,
    GoalProjectionRequest,
    UnresolvedGoalEvidence,
    goal_criterion_decision_scope,
    project_goal_completion,
)
from intergrax.runtime.nexus.orchestration.graph_runner import NexusGraphRunner
from intergrax.runtime.nexus.orchestration.task_finisher import build_nexus_task_result
from intergrax.runtime.nexus.planning.task_planner import NexusPlan
from intergrax.runtime.nexus.response.final_response_composer import FinalResponseComposer
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.sandbox.manager import SandboxSessionManager
from intergrax.runtime.task.task import TaskState
from intergrax.runtime.task.task_lifecycle import TaskLifecycle
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.runtime.task.task_trace import TaskTraceEmitter
from intergrax.runtime.workspace.manager import ShadowWorkspaceManager
from testing_support.builder import (
    build_task_for_tests,
    canonical_run_id_for_tests,
    canonical_task_id_for_tests,
)
from testing_support.graph_execution_context import bound_graph_execution_context
from testing_support.runtime_event_metric_scope_for_tests import (
    open_runtime_event_metric_scope_for_tests,
)
from testing_support.uaep_gate_stubs import UaepPipelineStubAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TENANT = "tenant-1"
_STAGE = VerificationStageKind("domain")
_A = GoalCriterionId("report-written")
_B = GoalCriterionId("totals-match")


def _goal(*, tenant_id: str = _TENANT) -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id=tenant_id,
        revision=1,
        parent=None,
        objective="produce the report",
        success_criteria=tuple(
            GoalSuccessCriterion(
                criterion_id=criterion_id,
                statement=f"{criterion_id} holds",
                mandatory=True,
                verification_stage_kind=_STAGE,
                verification_ref=f"check:{criterion_id}",
                evidence_expectation=f"evidence of {criterion_id}",
            )
            for criterion_id in (_A, _B)
        ),
        constraints=(),
        scope_refs=(),
        input_refs=(),
        budget_ref="budget:1",
        policy_refs=(),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id="user-1",
        accepted_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _execution() -> DecisionExecutionLineage:
    return DecisionExecutionLineage(
        task_id=canonical_task_id_for_tests("w2-04"),
        run_id=canonical_run_id_for_tests("w2-04"),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )


def _record(
    goal_ref: GoalRevisionRef,
    criterion_id: GoalCriterionId,
    execution: DecisionExecutionLineage,
    *,
    tenant_id: str = _TENANT,
    passed: bool = True,
    stage: VerificationStageKind = _STAGE,
    decision_id=None,
    version: int = 1,
) -> VerificationResult:
    ref = DecisionProposalRef(
        identity=DecisionIdentity(
            decision_id=decision_id or mint_decision_id(),
            version=DecisionVersion(version),
            scope=goal_criterion_decision_scope(goal_ref, criterion_id),
            tenant_id=tenant_id,
            execution=execution,
        ),
        lineage_ref=decision_lineage_ref(version=DecisionVersion(version)),
    )
    challenge = None
    if not passed:
        challenge = verification_challenge(
            proposal_ref=ref,
            stage=stage,
            requirement_code=validate_verification_requirement_code("criterion"),
            finding=verification_finding(code=validate_verification_finding_code("unmet"), message="totals differ"),
        )
    return verification_result(
        proposal_ref=ref,
        disposition=VerificationDisposition.PASSED if passed else VerificationDisposition.CHALLENGED,
        stage_records=(
            verification_stage_record(
                proposal_ref=ref,
                stage=stage,
                outcome=VerificationStageOutcome.PASSED if passed else VerificationStageOutcome.CHALLENGED,
                challenge=challenge,
            ),
        ),
    )


def _project(goal, execution, evidence, *, state=TaskState.VALIDATING):
    return project_goal_completion(
        goal=goal,
        goal_ref=goal.revision_ref,
        tenant_id=_TENANT,
        execution=execution,
        execution_state=state,
        evidence=evidence,
    )


def test_all_mandatory_criteria_with_current_evidence_are_verified_complete() -> None:
    goal, execution = _goal(), _execution()
    evidence = [_record(goal.revision_ref, key, execution) for key in (_A, _B)]

    projection = _project(goal, execution, evidence)

    assert projection.verdict is GoalCompletionVerdict.VERIFIED_COMPLETE
    assert projection.remaining_criteria == ()
    assert all(item.status is CriterionStatus.SATISFIED and item.evidence_refs for item in projection.criteria)
    assert projection == _project(goal, execution, list(reversed(evidence)))


def test_missing_evidence_is_explicitly_incomplete() -> None:
    goal, execution = _goal(), _execution()

    projection = _project(goal, execution, [_record(goal.revision_ref, _A, execution)])

    assert projection.verdict is GoalCompletionVerdict.INCOMPLETE
    assert projection.remaining_criteria == (_B,)
    missing = projection.criteria[1]
    assert (missing.status, missing.remaining_work) == (CriterionStatus.UNKNOWN, f"evidence of {_B}")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("revision", EvidenceRefusal.STALE_REVISION),
        ("goal", EvidenceRefusal.FOREIGN_GOAL),
        ("tenant", EvidenceRefusal.FOREIGN_TENANT),
        ("execution", EvidenceRefusal.FOREIGN_EXECUTION),
        ("stage", EvidenceRefusal.STAGE_NOT_COVERED),
    ],
)
def test_evidence_not_bound_to_the_current_work_is_refused(change: str, reason: EvidenceRefusal) -> None:
    goal, execution = _goal(), _execution()
    ref = goal.revision_ref
    kwargs: dict = {}
    record_ref, record_execution = ref, execution
    if change == "revision":
        record_ref = GoalRevisionRef(goal_id=ref.goal_id, revision=2, digest=ref.digest)
    elif change == "goal":
        record_ref = _goal().revision_ref
    elif change == "tenant":
        kwargs["tenant_id"] = "tenant-2"
    elif change == "execution":
        record_execution = replace(execution, attempt_id=mint_attempt_id())
    else:
        kwargs["stage"] = VerificationStageKind("other")

    projection = _project(
        goal,
        execution,
        [_record(record_ref, _A, record_execution, **kwargs), _record(ref, _B, execution)],
    )

    assert projection.verdict is GoalCompletionVerdict.INCOMPLETE
    assert projection.remaining_criteria == (_A,)
    refused = (*projection.unattributed, *projection.criteria[0].refused)
    assert [item.reason for item in refused] == [reason]


def test_unresolved_reference_blocks_a_passing_record() -> None:
    goal, execution = _goal(), _execution()
    evidence = [_record(goal.revision_ref, key, execution) for key in (_A, _B)]
    evidence.append(UnresolvedGoalEvidence(criterion_id=_A, reference="decision:gone"))

    projection = _project(goal, execution, evidence)

    assert projection.verdict is GoalCompletionVerdict.INCOMPLETE
    assert projection.criteria[0].status is CriterionStatus.UNKNOWN


def test_challenge_is_not_satisfied_and_names_the_blocker() -> None:
    goal, execution = _goal(), _execution()
    evidence = [
        _record(goal.revision_ref, _A, execution),
        _record(goal.revision_ref, _B, execution, passed=False),
    ]

    projection = _project(goal, execution, evidence)

    assert projection.criteria[1].status is CriterionStatus.NOT_SATISFIED
    assert projection.blocker == "totals differ"


def test_later_decision_version_supersedes_the_earlier_one() -> None:
    goal, execution = _goal(), _execution()
    decision_id = mint_decision_id()
    evidence = [
        _record(goal.revision_ref, _A, execution, passed=False, decision_id=decision_id),
        _record(goal.revision_ref, _A, execution, decision_id=decision_id, version=2),
        _record(goal.revision_ref, _B, execution),
    ]

    projection = _project(goal, execution, evidence)

    assert projection.verified
    assert [item.reason for item in projection.criteria[0].refused] == [EvidenceRefusal.SUPERSEDED]


def test_contradicting_results_of_one_decision_version_are_not_satisfied() -> None:
    goal, execution = _goal(), _execution()
    decision_id = mint_decision_id()
    evidence = [
        _record(goal.revision_ref, _A, execution, decision_id=decision_id),
        _record(goal.revision_ref, _A, execution, decision_id=decision_id, passed=False),
        _record(goal.revision_ref, _B, execution),
    ]

    projection = _project(goal, execution, evidence)

    assert projection.criteria[0].status is CriterionStatus.UNKNOWN


def test_failed_execution_is_never_verified_complete() -> None:
    goal, execution = _goal(), _execution()
    evidence = [_record(goal.revision_ref, key, execution) for key in (_A, _B)]

    projection = _project(goal, execution, evidence, state=TaskState.FAILED)

    assert projection.verdict is GoalCompletionVerdict.INCOMPLETE
    assert projection.blocker == "execution is failed"


def test_goal_of_another_tenant_or_revision_is_rejected() -> None:
    execution = _execution()
    with pytest.raises(GoalProjectionBindingError):
        _project(_goal(tenant_id="tenant-2"), execution, [])
    goal = _goal()
    with pytest.raises(GoalProjectionBindingError):
        project_goal_completion(
            goal=goal,
            goal_ref=_goal().revision_ref,
            tenant_id=_TENANT,
            execution=execution,
            execution_state=TaskState.VALIDATING,
            evidence=[],
        )


class _Reader:
    def __init__(self, criteria: tuple[GoalCriterionId, ...]) -> None:
        self._criteria = criteria

    def read(self, *, goal_ref, execution):
        return [_record(goal_ref, key, execution) for key in self._criteria]


async def _run_graph(goal_request: GoalProjectionRequest | None):
    registry = AgentRegistry()
    registry.register(UaepPipelineStubAgent(agent_id="agent_a", capability="cap.a"))
    task = build_task_for_tests(seed="w2-04-graph", tenant_id=_TENANT, user_id="user-1", message="run").model_copy(
        update={"state": TaskState.RUNNING}
    )
    events = MagicMock()
    events.publish = AsyncMock()
    events.publish_from_task_state = AsyncMock()
    validation_engine = MagicMock()
    validation_engine.validate.return_value = ValidationResult(valid=True)
    runner = NexusGraphRunner(
        registry=registry,
        graph_executor=GraphExecutor(registry),
        validation_engine=validation_engine,
        composer=FinalResponseComposer(),
        hitl=MagicMock(),
        events=events,
        finish_task=AsyncMock(),
        finalize_trace=AsyncMock(),
        maybe_checkpoint=AsyncMock(),
        attempt_lifecycle=AttemptLifecycleService(InMemoryAttemptLifecycleStore()),
        execution_terminal=ExecutionTerminalService(InMemoryExecutionTerminalStore()),
    )
    metric_scope = open_runtime_event_metric_scope_for_tests(task_id=task.task_id, run_id="r")
    try:
        with bound_graph_execution_context():
            outcome = await runner.run(
                task,
                plan=NexusPlan(task_id=task.task_id, classification="test"),
                graph=ExecutionGraph(
                    graph_id="graph_goal",
                    task_id=task.task_id,
                    nodes=[ExecutionNode(node_id="n1", agent_id="agent_a", capability="cap.a")],
                ),
                lifecycle=TaskLifecycle(),
                trace_emitter=MagicMock(spec=TaskTraceEmitter),
                runtime_event_metric_scope=metric_scope,
                goal_request=goal_request,
            )
    finally:
        metric_scope.close()
    return task, outcome


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("verified", "state"),
    [((_A, _B), TaskState.COMPLETED), ((_A,), TaskState.PARTIALLY_COMPLETED)],
)
async def test_graph_run_with_a_goal_completes_only_on_verified_criteria(verified, state) -> None:
    goal = _goal()

    task, outcome = await _run_graph(
        GoalProjectionRequest(goal=goal, goal_ref=goal.revision_ref, evidence=_Reader(verified))
    )

    assert task.state is state
    assert outcome.goal_completion is not None
    assert outcome.goal_completion.execution_state is state


@pytest.mark.asyncio
async def test_graph_run_without_a_goal_keeps_step_based_completion() -> None:
    task, outcome = await _run_graph(None)

    assert task.state is TaskState.COMPLETED
    assert outcome.goal_completion is None


@pytest.mark.asyncio
async def test_graph_run_with_partial_agent_work_is_not_completed(monkeypatch: pytest.MonkeyPatch) -> None:
    run_graph = GraphExecutor.execute

    async def _report_partial(self, *args, **kwargs):
        executions, *rest = await run_graph(self, *args, **kwargs)
        return [item.model_copy(update={"status": AgentExecutionStatus.PARTIAL}) for item in executions], *rest

    monkeypatch.setattr(GraphExecutor, "execute", _report_partial)

    task, _outcome = await _run_graph(None)

    assert task.state is TaskState.PARTIALLY_COMPLETED


@pytest.mark.parametrize(
    ("state", "expected"),
    [(TaskState.PARTIALLY_COMPLETED, "failed"), (TaskState.NEEDS_MORE_INFORMATION, "paused")],
)
def test_run_summary_without_a_goal_agrees_with_the_task_state(tmp_path, state, expected) -> None:
    result = _finish(tmp_path, state=state, verified=None)

    assert result.metadata[TaskResultMetadataKey.APPLICATION_RUN_SUMMARY]["terminal_status"] == expected


def _finish(tmp_path, *, state: TaskState, verified: tuple[GoalCriterionId, ...] | None):
    goal, execution = _goal(), _execution()
    task = build_task_for_tests(seed="w2-04", tenant_id=_TENANT, user_id="user-1", message="finish").model_copy(
        update={"state": state}
    )
    projection = (
        None
        if verified is None
        else _project(goal, execution, [_record(goal.revision_ref, key, execution) for key in verified])
    )
    return build_nexus_task_result(
        task,
        TaskTraceEmitter(run_id=execution.run_id, attempt_id=execution.attempt_id),
        answer="done",
        executions=[],
        validation=ValidationResult(valid=True),
        plan=None,
        retry_records=[],
        graph_id="graph_goal",
        composer=FinalResponseComposer(),
        event_bus=RuntimeEventBus(),
        shadow_manager=ShadowWorkspaceManager(root=tmp_path / "shadow"),
        sandbox_manager=SandboxSessionManager(root=tmp_path / "sandbox"),
        authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        goal_completion=projection,
    )


def test_task_result_carries_the_projection(tmp_path) -> None:
    result = _finish(tmp_path, state=TaskState.PARTIALLY_COMPLETED, verified=(_A,))

    payload = result.metadata[GOAL_COMPLETION_METADATA_KEY]
    assert payload["verdict"] == "incomplete"
    assert payload["remaining_criteria"] == [_B]


def test_run_summary_does_not_report_an_incomplete_goal_as_succeeded(tmp_path) -> None:
    unverified = _finish(tmp_path, state=TaskState.PARTIALLY_COMPLETED, verified=(_A,))
    verified = _finish(tmp_path, state=TaskState.COMPLETED, verified=(_A, _B))

    key = TaskResultMetadataKey.APPLICATION_RUN_SUMMARY
    assert unverified.metadata[key]["terminal_status"] == "failed"
    assert verified.metadata[key]["terminal_status"] == "succeeded"


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (TaskState.WAITING_FOR_HUMAN, "paused"),
        (TaskState.NEEDS_MORE_INFORMATION, "paused"),
        (TaskState.WAITING_FOR_RESOURCES, "paused"),
        (TaskState.CANCELLED, "cancelled"),
        (TaskState.FAILED, "failed"),
    ],
)
def test_run_summary_of_an_unverified_goal_agrees_with_the_task_state(tmp_path, state, expected) -> None:
    result = _finish(tmp_path, state=state, verified=(_A,))

    assert result.metadata[TaskResultMetadataKey.APPLICATION_RUN_SUMMARY]["terminal_status"] == expected


def test_finisher_refuses_completed_task_with_incomplete_goal(tmp_path) -> None:
    with pytest.raises(GoalProjectionBindingError):
        _finish(tmp_path, state=TaskState.COMPLETED, verified=(_A,))
