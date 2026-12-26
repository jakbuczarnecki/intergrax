# © Artur Czarnecki. All rights reserved.

"""Goal admission of a root Task, shared by the root entries (IIS-W2-03)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict

from intergrax.contracts.accepted_goal import GoalRevisionRef
from intergrax.contracts.admitted_root_governance_identity import AdmittedRootGovernanceIdentity
from intergrax.contracts.execution_identity import ExecutionId, RunId
from intergrax.runtime.execution.authority.goal_binding import (
    GOAL_ADMISSION_EVIDENCE_KEY,
    GOAL_ADMISSION_REFUSAL_KEY,
    AcceptedGoalSource,
    GoalAdmissionRefusal,
    accepted_goal_refusal,
    goal_admission_evidence,
    root_goal_refusal,
)
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.task.task import Task, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)


def goal_workspace_refusal(task: Task) -> GoalAdmissionRefusal | None:
    """A goal-bound root names its own workspace; a derived or fabricated id is not one."""
    if task.accepted_goal_ref is None:
        return None
    workspace = task.metadata.get("workspace_id")
    if not isinstance(workspace, str) or not workspace.strip():
        return GoalAdmissionRefusal.WORKSPACE_UNAVAILABLE
    return None


def require_goal_workspace_admission(
    admit: Callable[[Task], AdmittedRootGovernanceIdentity],
) -> Callable[[Task], AdmittedRootGovernanceIdentity]:
    """Wrap identity admission so every path that uses it refuses the same goal-bound roots."""

    def _admit(task: Task) -> AdmittedRootGovernanceIdentity:
        refusal = goal_workspace_refusal(task)
        if refusal is not None:
            # ValueError: the refusal every root entry already maps to a failed result.
            raise ValueError(f"goal {refusal.value}")
        return admit(task)

    return _admit


def root_goal_admission_refusal(
    task: Task,
    *,
    source: AcceptedGoalSource | None,
    resume_checkpoint: TaskCheckpoint | None,
) -> GoalAdmissionRefusal | None:
    goal_ref = task.accepted_goal_ref
    if resume_checkpoint is not None:
        # A resumed execution keeps the recorded reference: no replacing, no dropping.
        snapshot = resume_checkpoint.task_snapshot
        if isinstance(snapshot, Mapping):
            supplied = None if goal_ref is None else asdict(goal_ref)
            if snapshot.get("accepted_goal_ref") != supplied:
                return GoalAdmissionRefusal.GOAL_REFERENCE_MISMATCH
    refusal = root_goal_refusal(goal_ref)
    if refusal is not None or goal_ref is None:
        return refusal
    if source is None:
        return GoalAdmissionRefusal.ACCEPTED_GOAL_UNAVAILABLE
    return accepted_goal_refusal(
        goal_ref,
        tenant_id=task.tenant_id,
        goal=source.load_current_accepted_goal(tenant_id=task.tenant_id, goal_id=goal_ref.goal_id),
    )


def goal_refused_task_result(task: Task, run_id: RunId, reason: GoalAdmissionRefusal) -> TaskResult:
    return TaskResult(
        task_id=task.task_id,
        run_id=run_id,
        state=TaskState.FAILED,
        answer=f"root execution admission DENIED: goal {reason.value}",
        authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        metadata={GOAL_ADMISSION_REFUSAL_KEY: reason.value},
    )


def attach_goal_admission_evidence(
    result: TaskResult,
    goal_ref: GoalRevisionRef | None,
    execution_id: ExecutionId,
) -> TaskResult:
    if goal_ref is not None:
        result.metadata[GOAL_ADMISSION_EVIDENCE_KEY] = goal_admission_evidence(
            goal_ref,
            execution_id=execution_id,
            parent_execution_id=None,
        )
    return result
