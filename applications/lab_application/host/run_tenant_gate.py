# © Artur Czarnecki. All rights reserved.

"""A lab host composed for a tenant runs only that tenant's tasks (AFS-W7-10, EX-D4-04)."""

from __future__ import annotations

import logging

from intergrax.contracts.execution_identity import AttemptId, ExecutionId, RunId
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.task.task import Task, TaskResult

_LOGGER = logging.getLogger(__name__)


class LabHostTenantExecutionPort:
    """Refuses a task of another tenant before it reaches the host's tenant-bound composition."""

    def __init__(self, inner: HostTaskExecutionPort, *, tenant_id: str) -> None:
        self._inner = inner
        self._tenant_id = tenant_id

    async def execute(
        self,
        task: Task,
        *,
        run_id: RunId | None = None,
        attempt_id: AttemptId | None = None,
        execution_id: ExecutionId | None = None,
        resume_checkpoint: TaskCheckpoint | None = None,
        restore_existing_execution: bool = False,
    ) -> TaskResult:
        if task.tenant_id != self._tenant_id:
            _LOGGER.warning("lab run refused: lab_host_tenant_mismatch (task_id=%s)", task.task_id)
            raise PermissionError("lab_host_tenant_mismatch")
        return await self._inner.execute(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
            resume_checkpoint=resume_checkpoint,
            restore_existing_execution=restore_existing_execution,
        )
