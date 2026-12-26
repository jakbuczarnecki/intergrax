# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08: typed stop reason, bounded waits, reserved escalation, read-only reconstruction."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from intergrax.contracts.accepted_goal import AcceptedGoalId, GoalRevisionRef
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType, HumanRequest
from intergrax.contracts.autonomous_work.obstacle_recovery import RecoveryStrategy
from intergrax.contracts.execution_continuation import ExecutionContinuationLifecycleState
from intergrax.contracts.execution_identity import (
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.execution_reconstruction_models import (
    ExecutionReconstruction,
    RuntimeHistoryCompleteness,
)
from intergrax.contracts.execution_retry import ExecutionRecoverySelection
from intergrax.contracts.execution_terminal import ExecutionTerminalOutcome
from intergrax.contracts.human_approver import local_development_approver_evidence
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.execution.retry.service import classify_retry_failure
from intergrax.runtime.human.escalation import (
    EscalationRefused,
    answer_binding_violation,
    reconstruct_stop,
    reserved_escalation_request,
)
from intergrax.runtime.human.models import EscalationOutcome, EscalationTarget
from intergrax.runtime.human.pause import CONTROLLED_STOP_REASON_KEY, HumanPauseCoordinator
from intergrax.runtime.human.request_contract import HumanTimeoutCoordinator
from intergrax.runtime.interrupts.handler import (
    DEFAULT_HUMAN_WAIT_SECONDS,
    ExecutionInterruptHandler,
    bounded_human_wait,
)
from intergrax.runtime.nexus.orchestration.hitl_runner import NexusHitlRunner
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_state import (
    ControlledStopReason,
    TaskState,
    stop_reason_matches_state,
    terminal_outcome_for_task_state,
)

pytestmark = pytest.mark.unit

_GOAL = GoalRevisionRef(goal_id=AcceptedGoalId("goal_" + "0" * 32), revision=2, digest="sha256:" + "0" * 64)


def _recovery(chosen: RecoveryStrategy, *, denied: bool = False) -> ExecutionRecoverySelection:
    return ExecutionRecoverySelection(
        obstacle=None,
        classification=classify_retry_failure(reason="provider_failed", policy_blocked=denied),
        chosen=chosen,
        refused=(),
        evidence=("attempt=3/3",),
    )


def _request(**changes: object) -> HumanRequest:
    fields: dict[str, object] = {
        "request_id": "hr-1",
        "reservation": PolicyDecision(action=PolicyAction.REQUIRE_HUMAN, reason="spend_reserved"),
        "recovery": _recovery(RecoveryStrategy.STOP),
        "options": ("approve", "reject"),
        "consequence_of_no_answer": "the run fails",
        "timeout_seconds": 3600,
        "run_id": "run-1",
        "goal_ref": _GOAL,
        "authorized_user_id": "owner",
    }
    return reserved_escalation_request(**{**fields, **changes})


def _task() -> Task:
    return Task(tenant_id="t1", user_id="u1", message="x")


def _project(task: Task, request: HumanRequest, state: ExecutionContinuationLifecycleState) -> None:
    def project(pending: object) -> None:
        task.runtime.governance.human_request = request

    HumanPauseCoordinator.project_continuation(
        task,
        SimpleNamespace(lifecycle_state=state),
        projection_sink=SimpleNamespace(project=project),
    )


def test_stop_reason_maps_to_existing_states_and_terminal_values() -> None:
    assert stop_reason_matches_state(ControlledStopReason.CANCELLED, TaskState.CANCELLED)
    assert not stop_reason_matches_state(ControlledStopReason.WAITING_FOR_HUMAN, TaskState.COMPLETED)
    assert terminal_outcome_for_task_state(TaskState.FAILED) is ExecutionTerminalOutcome.FAILED
    assert terminal_outcome_for_task_state(TaskState.WAITING_FOR_HUMAN) is None


def test_handler_bounds_a_human_request_without_deadline() -> None:
    resolution = ExecutionInterruptHandler().resolve_decision(
        AgentDecision(type=AgentDecisionType.REQUEST_HUMAN, reason="check"),
        task_id="task",
        run_id="run",
        agent_id="agent",
    )
    assert resolution.human_request is not None
    assert resolution.human_request.timeout_seconds == DEFAULT_HUMAN_WAIT_SECONDS
    assert resolution.human_request.default_on_timeout is AgentDecisionType.FAIL
    assert resolution.stop_reason is ControlledStopReason.WAITING_FOR_HUMAN


def test_configured_wait_is_kept() -> None:
    request = HumanRequest(request_id="hr", prompt="p", timeout_seconds=60, default_on_timeout=AgentDecisionType.CANCEL)
    assert bounded_human_wait(request, default_wait_seconds=10) is request


def test_canonical_wait_gets_a_deadline_that_a_repeated_projection_does_not_move() -> None:
    task = _task()
    request = HumanRequest(request_id="hr", prompt="p")
    waiting = ExecutionContinuationLifecycleState.WAITING_FOR_HUMAN

    _project(task, request, waiting)
    gov = task.runtime.governance
    first_deadline = gov.human_request_expires_at
    _project(task, request, waiting)

    assert first_deadline is not None
    assert gov.human_request_expires_at == first_deadline
    assert gov.human_request.default_on_timeout is AgentDecisionType.FAIL
    assert task.metadata[CONTROLLED_STOP_REASON_KEY] == ControlledStopReason.WAITING_FOR_HUMAN.value


def test_rejected_continuation_records_a_denied_stop() -> None:
    task = _task()
    _project(task, HumanRequest(request_id="hr", prompt="p"), ExecutionContinuationLifecycleState.REJECTED)
    assert task.metadata[CONTROLLED_STOP_REASON_KEY] == ControlledStopReason.DENIED.value


@pytest.mark.parametrize(
    "changes",
    [
        {"reservation": PolicyDecision(action=PolicyAction.ALLOW, reason="allowed")},
        {"recovery": _recovery(RecoveryStrategy.RETRY)},
        {"recovery": _recovery(RecoveryStrategy.REPLAN)},
        {"recovery": _recovery(RecoveryStrategy.STOP, denied=True)},
        {"options": ()},
        {"consequence_of_no_answer": " "},
        {"authorized_user_id": ""},
    ],
)
def test_escalation_is_refused_unless_reserved_and_exhausted(changes: dict[str, object]) -> None:
    with pytest.raises(EscalationRefused):
        _request(**changes)


def test_escalation_request_states_its_case_and_never_defaults_to_approval() -> None:
    request = _request(recovery=_recovery(RecoveryStrategy.ESCALATE))
    assert request.default_on_timeout is AgentDecisionType.FAIL
    assert request.timeout_seconds == 3600
    assert "attempt=3/3" in request.prompt
    assert "the run fails" in request.prompt


@pytest.mark.parametrize(
    ("run_id", "goal_ref", "actor_id", "accepted"),
    [
        ("run-1", _GOAL, "owner", True),
        ("run-2", _GOAL, "owner", False),
        ("run-1", None, "owner", False),
        ("run-1", _GOAL, "other", False),
    ],
)
def test_answer_must_fit_the_run_goal_revision_and_principal(
    run_id: str, goal_ref: GoalRevisionRef | None, actor_id: str, accepted: bool
) -> None:
    violation = answer_binding_violation(
        _request(),
        run_id=run_id,
        goal_ref=goal_ref,
        approver=local_development_approver_evidence(tenant_id="t1", actor_id=actor_id),
    )
    assert (violation is None) is accepted


def test_escalation_event_payload_carries_tried_options_and_reason() -> None:
    task = _task()
    task.runtime.governance.human_request = _request()
    payload = NexusHitlRunner._escalation_payload(
        task,
        EscalationOutcome(target=EscalationTarget.HUMAN_OPERATOR, level=1, message="m"),
        tried=["attempt=3/3"],
    )
    assert payload["stop_reason"] == ControlledStopReason.WAITING_FOR_HUMAN.value
    assert payload["tried"] == ["attempt=3/3"]
    assert payload["options"] == ["approve", "reject"]
    assert payload["on_no_answer"] == AgentDecisionType.FAIL.value


def test_cancellation_closes_the_wait_and_keeps_the_request() -> None:
    task = _task()
    HumanTimeoutCoordinator.attach_to_task(task, HumanRequest(request_id="hr", prompt="p"))

    CancellationCoordinator.request(task, reason="operator")

    assert task.runtime.governance.human_request is not None
    assert HumanTimeoutCoordinator.is_expired(task)


def test_reconstruction_declares_unsupported_replay_and_missing_evidence() -> None:
    reconstruction = ExecutionReconstruction(
        tenant_id="t1",
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        causal_evidence=(),
        positioned_events=(),
        attempts=(),
        runtime_history_completeness=RuntimeHistoryCompleteness.TRUNCATED,
    )
    reason, chain, limitations = reconstruct_stop(reconstruction)
    assert reason is None
    assert chain == ()
    assert any("replay" in item for item in limitations)
    assert any("truncated" in item for item in limitations)
    assert any("no stop reason" in item for item in limitations)


def test_expired_deadline_uses_the_recorded_instant() -> None:
    task = _task()
    HumanTimeoutCoordinator.attach_to_task(
        task,
        HumanRequest(request_id="hr", prompt="p", timeout_seconds=60),
    )
    task.runtime.governance.human_request_expires_at = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    assert HumanTimeoutCoordinator.is_expired(task)
