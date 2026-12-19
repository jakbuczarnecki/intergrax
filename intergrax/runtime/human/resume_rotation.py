"""Single predicate for a resume that rotated the root execution id."""

from __future__ import annotations

from intergrax.contracts.execution_identity import (
    peek_active_execution_id,
    peek_active_execution_identity,
)


def resume_root_rotated(*, resolved_execution: str, governed_run_id: str, governed_task_id: str, task_id: str) -> bool:
    """True only when the approval is applied in the resumed execution of the same run and task.

    A real resume mints a new root ExecutionId, so the governed continuation keeps the paused one.
    The rotation is accepted only if an active execution identity exists, the active execution is
    the resolved one, and the continuation run and task are the active run and this task.
    """
    active_identity = peek_active_execution_identity()
    active_execution = peek_active_execution_id()
    return (
        active_identity is not None
        and active_execution is not None
        and str(active_execution) == str(resolved_execution)
        and str(governed_run_id) == str(active_identity[0])
        and str(governed_task_id) == str(task_id)
    )
