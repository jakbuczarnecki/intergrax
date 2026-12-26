# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Accepted-goal binding of canonical execution identity (IIS-W2-02).

Execution carries a :class:`GoalRevisionRef` next to its own identity; it mints no goal
identity and keeps no goal state. The root binds the reference admitted for its Task, a
child inherits exactly that reference, and work without a goal binds nothing.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from intergrax.contracts.accepted_goal import AcceptedGoal, AcceptedGoalId, GoalRevisionRef
from intergrax.contracts.execution_identity import ExecutionId

GOAL_ADMISSION_EVIDENCE_KEY = "goal_admission"
GOAL_ADMISSION_REFUSAL_KEY = "goal_admission_refusal"


class GoalAdmissionRefusal(StrEnum):
    """Why Execution refused to admit work under a goal reference."""

    ACCEPTED_GOAL_UNAVAILABLE = "accepted_goal_unavailable"
    TENANT_MISMATCH = "tenant_mismatch"
    GOAL_IDENTITY_MISMATCH = "goal_identity_mismatch"
    STALE_REVISION = "stale_revision"
    UNKNOWN_REVISION = "unknown_revision"
    DIGEST_MISMATCH = "digest_mismatch"
    PARENT_IDENTITY_MISMATCH = "parent_identity_mismatch"
    GOAL_REFERENCE_MISMATCH = "goal_reference_mismatch"
    WORKSPACE_UNAVAILABLE = "workspace_unavailable"
    COMPETING_EXECUTION_IDENTITY = "competing_execution_identity"


class GoalAdmissionRefusedError(RuntimeError):
    """Execution admission refused; ``reason`` is the typed cause."""

    def __init__(self, reason: GoalAdmissionRefusal) -> None:
        super().__init__(f"goal admission refused: {reason.value}")
        self.reason = reason


class AcceptedGoalSource(Protocol):
    """Host-composed read of the current accepted revision of a goal."""

    def load_current_accepted_goal(
        self,
        *,
        tenant_id: str,
        goal_id: AcceptedGoalId,
    ) -> AcceptedGoal | None:
        """Return the current accepted revision visible to ``tenant_id``, else ``None``."""


def accepted_goal_refusal(
    goal_ref: GoalRevisionRef,
    *,
    tenant_id: str,
    goal: AcceptedGoal | None,
) -> GoalAdmissionRefusal | None:
    """Check a reference against the current accepted revision; ``None`` admits."""
    if goal is None:
        return GoalAdmissionRefusal.ACCEPTED_GOAL_UNAVAILABLE
    if goal.tenant_id != tenant_id:
        return GoalAdmissionRefusal.TENANT_MISMATCH
    if goal.goal_id != goal_ref.goal_id:
        return GoalAdmissionRefusal.GOAL_IDENTITY_MISMATCH
    if goal_ref.revision < goal.revision:
        return GoalAdmissionRefusal.STALE_REVISION
    if goal_ref.revision > goal.revision:
        return GoalAdmissionRefusal.UNKNOWN_REVISION
    if goal_ref.digest != goal.digest:
        return GoalAdmissionRefusal.DIGEST_MISMATCH
    return None


@dataclass(frozen=True, slots=True)
class ActiveGoalBinding:
    """Admitted goal reference of the active execution and its place in the tree."""

    goal_ref: GoalRevisionRef
    execution_id: ExecutionId
    parent_execution_id: ExecutionId | None = None


_active_goal_binding: ContextVar[ActiveGoalBinding | None] = ContextVar(
    "active_goal_binding",
    default=None,
)


def peek_active_goal_binding() -> ActiveGoalBinding | None:
    """Goal reference, execution id and parent id of the active execution."""
    return _active_goal_binding.get()


def peek_active_goal_ref() -> GoalRevisionRef | None:
    """Goal revision the active execution works for, or ``None``."""
    binding = _active_goal_binding.get()
    return None if binding is None else binding.goal_ref


def root_goal_refusal(goal_ref: GoalRevisionRef | None) -> GoalAdmissionRefusal | None:
    """Refuse a second goal-bearing root inside a goal-bound execution."""
    active = _active_goal_binding.get()
    if active is None or goal_ref is None:
        return None
    if goal_ref != active.goal_ref:
        return GoalAdmissionRefusal.GOAL_REFERENCE_MISMATCH
    return GoalAdmissionRefusal.COMPETING_EXECUTION_IDENTITY


def bind_root_goal_binding(
    goal_ref: GoalRevisionRef | None,
    *,
    execution_id: ExecutionId,
) -> Token[ActiveGoalBinding | None]:
    """Bind the root execution's goal.

    A root without a goal binds nothing, also when started inside a goal-bound execution
    (for example compensation): it is not a child and must not inherit that goal.
    """
    refusal = root_goal_refusal(goal_ref)
    if refusal is not None:
        raise GoalAdmissionRefusedError(refusal)
    if goal_ref is None:
        return _active_goal_binding.set(None)
    return _active_goal_binding.set(ActiveGoalBinding(goal_ref=goal_ref, execution_id=execution_id))


def inherited_goal_ref(parent_execution_id: ExecutionId) -> GoalRevisionRef | None:
    """Reference a child of ``parent_execution_id`` must carry; there is no override."""
    active = _active_goal_binding.get()
    if active is None:
        return None
    if active.execution_id != parent_execution_id:
        raise GoalAdmissionRefusedError(GoalAdmissionRefusal.PARENT_IDENTITY_MISMATCH)
    return active.goal_ref


def bind_child_goal_binding(
    goal_ref: GoalRevisionRef,
    *,
    execution_id: ExecutionId,
    parent_execution_id: ExecutionId,
) -> Token[ActiveGoalBinding | None]:
    return _active_goal_binding.set(
        ActiveGoalBinding(
            goal_ref=goal_ref,
            execution_id=execution_id,
            parent_execution_id=parent_execution_id,
        )
    )


def reset_goal_binding(token: Token[ActiveGoalBinding | None]) -> None:
    _active_goal_binding.reset(token)


def goal_admission_evidence(
    goal_ref: GoalRevisionRef,
    *,
    execution_id: ExecutionId,
    parent_execution_id: ExecutionId | None,
) -> dict[str, str | int | None]:
    """Flat record of one admitted goal-bound execution."""
    return {
        "goal_id": goal_ref.goal_id,
        "goal_revision": goal_ref.revision,
        "goal_digest": goal_ref.digest,
        "execution_id": execution_id,
        "parent_execution_id": parent_execution_id,
    }
