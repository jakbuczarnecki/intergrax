# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Task lifecycle state enum (shared without task runtime imports)."""

from __future__ import annotations

from enum import Enum, StrEnum

from intergrax.contracts.execution_retry import (
    ExecutionFailureKind,
    ObstacleClass,
    ObstacleDisposition,
    ObstacleRecoverability,
    ObstacleUncertainty,
)
from intergrax.contracts.execution_terminal import ExecutionTerminalOutcome


class TaskState(str, Enum):  # noqa: UP042 - existing wire type
    CREATED = "created"
    CLASSIFIED = "classified"
    PLANNED = "planned"
    WAITING_FOR_RESOURCES = "waiting_for_resources"
    WAITING_FOR_HUMAN = "waiting_for_human"
    RUNNING = "running"
    VALIDATING = "validating"
    COMPLETED = "completed"
    PARTIALLY_COMPLETED = "partially_completed"
    NEEDS_MORE_INFORMATION = "needs_more_information"
    FAILED = "failed"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


_TERMINAL_TASK_STATES_FOR_EXPOSURE = frozenset(
    {
        TaskState.COMPLETED,
        TaskState.PARTIALLY_COMPLETED,
        TaskState.FAILED,
        TaskState.CANCELLED,
        TaskState.EXPIRED,
    },
)


def task_state_requires_authoritative_exposure(state: TaskState) -> bool:
    if type(state) is not TaskState:
        raise TypeError("state must be TaskState")
    return state in _TERMINAL_TASK_STATES_FOR_EXPOSURE


class ControlledStopReason(StrEnum):
    """Why a task stopped or waits. A reading of ``TaskState``, never a state of its own."""

    COMPLETED = "completed"
    IMPOSSIBLE = "impossible"
    DENIED = "denied"
    BUDGET_EXHAUSTED = "budget_exhausted"
    NON_PROGRESS = "non_progress"
    CANCELLED = "cancelled"
    WAITING_FOR_HUMAN = "waiting_for_human"
    AWAITING_RECONCILIATION = "awaiting_reconciliation"


_STATES_FOR_STOP_REASON: dict[ControlledStopReason, frozenset[TaskState]] = {
    ControlledStopReason.COMPLETED: frozenset({TaskState.COMPLETED, TaskState.PARTIALLY_COMPLETED}),
    ControlledStopReason.IMPOSSIBLE: frozenset({TaskState.FAILED}),
    ControlledStopReason.DENIED: frozenset({TaskState.FAILED, TaskState.EXPIRED}),
    ControlledStopReason.BUDGET_EXHAUSTED: frozenset({TaskState.FAILED, TaskState.EXPIRED}),
    ControlledStopReason.NON_PROGRESS: frozenset({TaskState.FAILED}),
    ControlledStopReason.CANCELLED: frozenset({TaskState.CANCELLED}),
    ControlledStopReason.WAITING_FOR_HUMAN: frozenset({TaskState.WAITING_FOR_HUMAN, TaskState.NEEDS_MORE_INFORMATION}),
    ControlledStopReason.AWAITING_RECONCILIATION: frozenset(
        {TaskState.WAITING_FOR_HUMAN, TaskState.FAILED, TaskState.CANCELLED}
    ),
}

_DENIED_KINDS = frozenset(
    {
        ExecutionFailureKind.GOVERNANCE_DENIED,
        ExecutionFailureKind.AUTHORITY_DENIED,
        ExecutionFailureKind.TRUST_DENIED,
        ExecutionFailureKind.TERMINAL_DENY,
    }
)


def task_states_for_stop_reason(reason: ControlledStopReason) -> frozenset[TaskState]:
    return _STATES_FOR_STOP_REASON[reason]


def stop_reason_matches_state(reason: ControlledStopReason, state: TaskState) -> bool:
    return state in _STATES_FOR_STOP_REASON[reason]


def terminal_outcome_for_task_state(state: TaskState) -> ExecutionTerminalOutcome | None:
    """Existing terminal value for ``state``; ``None`` while the run is not settled."""
    if state in (TaskState.COMPLETED, TaskState.PARTIALLY_COMPLETED):
        return ExecutionTerminalOutcome.COMPLETED
    if state in (TaskState.FAILED, TaskState.EXPIRED):
        return ExecutionTerminalOutcome.FAILED
    if state is TaskState.CANCELLED:
        return ExecutionTerminalOutcome.CANCELLED
    return None


def stop_reason_for_obstacle(disposition: ObstacleDisposition) -> ControlledStopReason:
    """Reason to report when a run stops on ``disposition``; it does not decide that it stops."""
    if (
        disposition.obstacle_class is ObstacleClass.UNCERTAIN_EXTERNAL_EFFECT
        or disposition.recoverability is ObstacleRecoverability.RECONCILE_BEFORE_ANY_ACTION
        or disposition.uncertainty is ObstacleUncertainty.UNCERTAIN
    ):
        return ControlledStopReason.AWAITING_RECONCILIATION
    if (
        disposition.obstacle_class is ObstacleClass.EXHAUSTED_BUDGET
        or disposition.safe_stop is ExecutionFailureKind.BUDGET_EXHAUSTED
    ):
        return ControlledStopReason.BUDGET_EXHAUSTED
    if disposition.obstacle_class is ObstacleClass.STALLED_WORKFLOW:
        return ControlledStopReason.NON_PROGRESS
    if disposition.obstacle_class is ObstacleClass.TENANT_ISOLATION_ATTEMPT or disposition.safe_stop in _DENIED_KINDS:
        return ControlledStopReason.DENIED
    if disposition.safe_stop is ExecutionFailureKind.CANCELLED:
        return ControlledStopReason.CANCELLED
    return ControlledStopReason.IMPOSSIBLE
