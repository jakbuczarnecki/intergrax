# © Artur Czarnecki. All rights reserved.

"""Scoped access to long-running checkpoints for SFX jobs.

``TaskCheckpointPersistence`` is tenant-scoped only, so the workspace is carried in the task id.
"""

from __future__ import annotations

from intergrax.runtime.long_running.checkpoint_revision import (
    CheckpointIdConflictError,
    CheckpointRevisionRequiredError,
    StaleCheckpointWriteError,
)
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointPersistence

from .errors import SfxConflict, SfxScopeViolation
from .scope import SfxScope


def sfx_task_id(scope: SfxScope, job_id: str) -> str:
    """Task id of an SFX job; the length prefix keeps workspaces unambiguous."""
    if not job_id:
        raise SfxScopeViolation("job_id must be non-empty")
    return f"sfx:{len(scope.workspace_id)}:{scope.workspace_id}:{job_id}"


class ScenarioCheckpointStore:
    def __init__(self, persistence: TaskCheckpointPersistence) -> None:
        self._persistence = persistence

    def save(
        self,
        scope: SfxScope,
        job_id: str,
        checkpoint: TaskCheckpoint,
        *,
        expected_revision: int | None,
    ) -> TaskCheckpoint:
        """Compare-and-swap save; ``expected_revision=None`` only creates the stream."""
        if checkpoint.tenant_id != scope.tenant_id or checkpoint.task_id != sfx_task_id(scope, job_id):
            raise SfxScopeViolation("checkpoint does not belong to the caller scope and job")
        try:
            return self._persistence.save(checkpoint, expected_revision=expected_revision)
        except (StaleCheckpointWriteError, CheckpointRevisionRequiredError, CheckpointIdConflictError) as exc:
            raise SfxConflict("checkpoint revision conflict") from exc

    def latest(self, scope: SfxScope, job_id: str) -> TaskCheckpoint | None:
        return self._persistence.get_latest(sfx_task_id(scope, job_id), scope.tenant_id)

    def history(self, scope: SfxScope, job_id: str) -> tuple[TaskCheckpoint, ...]:
        return tuple(self._persistence.list_for_task(sfx_task_id(scope, job_id), scope.tenant_id))
