# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08: typed stop reason, bounded waits, reserved escalation, read-only reconstruction."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType, HumanRequest
from intergrax.contracts.execution_identity import (
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.execution_reconstruction_models import (
    ExecutionReconstruction,
    RuntimeHistoryCompleteness,
)
from intergrax.contracts.execution_retry import (
    ExecutionRetryAction,
    ExecutionRetryEligibilityResult,
)
from intergrax.contracts.execution_terminal import ExecutionTerminalOutcome
from intergrax.contracts.human_approver import local_development_approver_evidence
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.human.escalation import (
    BoundedWait,
    DecisionBinding,
    EscalationRefused,
    ReservedEscalation,
    ReservedEscalationAnswer,
    WaitTrigger,
    accept_reserved_answer,
    bounded_wait_for_task,
    reconstruct_stop,
)
from intergrax.runtime.human.request_contract import HumanTimeoutCoordinator
from intergrax.runtime.interrupts.handler import (
    DEFAULT_HUMAN_WAIT_SECONDS,
    ExecutionInterruptHandler,
    bounded_human_wait,
)
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_state import (
    ControlledStopReason,
    TaskState,
    stop_reason_matches_state,
    terminal_outcome_for_task_state,
)

pytestmark = pytest.mark.unit

_NOW = datetime.now(UTC)
_BINDING = DecisionBinding(run_id="run-1", goal_id="goal-1", goal_revision=2, plan_id="plan-1", plan_revision=3)


def _escalation(**changes: object) -> ReservedEscalation:
    base = ReservedEscalation(
        escalation_id="esc-1",
        human_request_id="hr-1",
        tenant_id="t1",
        authorized_user_id="owner",
        binding=_BINDING,
        reservation=PolicyDecision(action=PolicyAction.REQUIRE_HUMAN, reason="spend_reserved"),
        recovery=ExecutionRetryEligibilityResult(action=ExecutionRetryAction.FAIL, reason="no_alternative"),
        tried=("permitted model",),
        options=("approve", "reject"),
        consequence_of_no_answer="the run fails",
        wait=BoundedWait(trigger=WaitTrigger.HUMAN_ANSWER, deadline_at_utc=_NOW + timedelta(hours=1)),
    )
    return replace(base, **changes)


def _answer(**changes: object) -> ReservedEscalationAnswer:
    base = ReservedEscalationAnswer(
        escalation_id="esc-1",
        binding=_BINDING,
        approver=local_development_approver_evidence(tenant_id="t1", actor_id="owner"),
        option="approve",
    )
    return replace(base, **changes)


def _task() -> Task:
    return Task(tenant_id="t1", user_id="u1", message="x")


def test_stop_reason_maps_to_existing_states_and_terminal_values() -> None:
    assert stop_reason_matches_state(ControlledStopReason.CANCELLED, TaskState.CANCELLED)
    assert not stop_reason_matches_state(ControlledStopReason.WAITING_FOR_HUMAN, TaskState.COMPLETED)
    assert terminal_outcome_for_task_state(TaskState.FAILED) is ExecutionTerminalOutcome.FAILED
    assert terminal_outcome_for_task_state(TaskState.WAITING_FOR_HUMAN) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"trigger": "human_answer"},
        {"deadline_at_utc": None},
        {"on_expiry": ControlledStopReason.COMPLETED},
    ],
)
def test_unbounded_or_approving_wait_is_refused(changes: dict[str, object]) -> None:
    fields: dict[str, object] = {"trigger": WaitTrigger.HUMAN_ANSWER, "deadline_at_utc": _NOW}
    with pytest.raises(EscalationRefused):
        BoundedWait(**{**fields, **changes})


def test_expired_wait_ends_in_a_safe_stop() -> None:
    wait = BoundedWait(trigger=WaitTrigger.HUMAN_ANSWER, deadline_at_utc=_NOW)
    assert wait.expired_stop_reason(_NOW - timedelta(seconds=1)) is None
    assert wait.expired_stop_reason(_NOW) is ControlledStopReason.DENIED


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


@pytest.mark.parametrize(
    "changes",
    [
        {"reservation": PolicyDecision(action=PolicyAction.ALLOW, reason="allowed")},
        {"recovery": ExecutionRetryEligibilityResult(action=ExecutionRetryAction.RETRY)},
        {"tried": ()},
        {"consequence_of_no_answer": " "},
    ],
)
def test_escalation_is_refused_unless_reserved_and_exhausted(changes: dict[str, object]) -> None:
    with pytest.raises(EscalationRefused):
        _escalation(**changes)


def test_authorized_answer_for_the_exact_revision_is_accepted() -> None:
    answer = _answer()
    accepted = accept_reserved_answer(_task(), _escalation(), answer, current=_BINDING, now=_NOW)
    assert accepted is answer


@pytest.mark.parametrize(
    ("answer_changes", "current", "now"),
    [
        ({"approver": local_development_approver_evidence(tenant_id="t1", actor_id="other")}, _BINDING, _NOW),
        ({"binding": replace(_BINDING, plan_revision=4)}, _BINDING, _NOW),
        ({}, replace(_BINDING, goal_revision=3), _NOW),
        ({"option": "widen"}, _BINDING, _NOW),
        ({}, _BINDING, _NOW + timedelta(hours=2)),
    ],
)
def test_other_answers_are_refused(answer_changes: dict[str, object], current: DecisionBinding, now: datetime) -> None:
    with pytest.raises(EscalationRefused):
        accept_reserved_answer(_task(), _escalation(), _answer(**answer_changes), current=current, now=now)


def test_escalation_request_never_defaults_to_approval() -> None:
    request = _escalation().to_human_request(now=_NOW)
    assert request.default_on_timeout is AgentDecisionType.FAIL
    assert request.timeout_seconds == 3600


def test_cancellation_closes_the_wait_and_keeps_the_request() -> None:
    task = _task()
    HumanTimeoutCoordinator.attach_to_task(task, HumanRequest(request_id="hr", prompt="p"))
    with pytest.raises(EscalationRefused):
        bounded_wait_for_task(task)

    CancellationCoordinator.request(task, reason="operator")

    assert task.runtime.governance.human_request is not None
    assert HumanTimeoutCoordinator.is_expired(task)


def test_reconstruction_declares_unsupported_replay_and_missing_events() -> None:
    reconstruction = ExecutionReconstruction(
        tenant_id="t1",
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        causal_evidence=(),
        positioned_events=(),
        attempts=(),
        runtime_history_completeness=RuntimeHistoryCompleteness.TRUNCATED,
    )
    view = reconstruct_stop(reconstruction, state=TaskState.FAILED, reason=ControlledStopReason.NON_PROGRESS)
    assert view.cause is None
    assert view.terminal_outcome is ExecutionTerminalOutcome.FAILED
    assert any("replay" in item for item in view.limitations)
    assert any("truncated" in item for item in view.limitations)
    with pytest.raises(EscalationRefused):
        reconstruct_stop(reconstruction, state=TaskState.COMPLETED, reason=ControlledStopReason.DENIED)
