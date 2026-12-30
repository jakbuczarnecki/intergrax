# © Artur Czarnecki. All rights reserved.

"""One host serves one tenant: a task of another tenant is refused before execution."""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields

from intergrax.contracts.execution_identity import AttemptId, ExecutionId, RunId
from intergrax.contracts.root_execution_launch import (
    RootExecutionLaunchDisposition,
    RootExecutionLaunchRequest,
    RootExecutionLaunchResult,
)
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.execution.request import ExecutionRequest
from intergrax.runtime.execution.task_adapter import TaskExecutionInput
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.task.task import Task, TaskResult

_LOGGER = logging.getLogger(__name__)

HOST_TENANT_MISMATCH = "host_tenant_mismatch"


class HostTenantRefused(PermissionError):
    """A task of another tenant; the message never names the host's tenant."""


def refuse_foreign_host_tenant(
    *,
    task_tenant_id: str,
    host_tenant_id: str,
    task_id: str,
    code: str = HOST_TENANT_MISMATCH,
    refusal: type[HostTenantRefused] = HostTenantRefused,
) -> None:
    """Fail closed when a host bound to a tenant is asked to run a task of another one."""
    if host_tenant_id and task_tenant_id != host_tenant_id:
        _LOGGER.warning("run refused: %s (task_id=%s)", code, task_id)
        raise refusal(code)


@dataclass(frozen=True, slots=True)
class TenantBoundHostTaskExecution(HostTaskExecution):
    """Host task execution of a composed host: it runs only the host tenant's tasks."""

    _host_tenant_id: str = ""

    @classmethod
    def bind(cls, execution: HostTaskExecution, *, tenant_id: str) -> TenantBoundHostTaskExecution:
        """``execution`` bound to ``tenant_id``; every dependency is carried over unchanged."""
        carried = {item.name: getattr(execution, item.name) for item in fields(HostTaskExecution) if item.init}
        return cls(**carried, _host_tenant_id=tenant_id.strip())

    async def launch_root_execution(
        self,
        task: Task,
        launch: RootExecutionLaunchRequest[ExecutionRequest[TaskExecutionInput, TaskResult]],
    ) -> RootExecutionLaunchResult[TaskResult]:
        """The second entry point of the host: a foreign task is denied before anything reads it."""
        try:
            refuse_foreign_host_tenant(
                task_tenant_id=task.tenant_id,
                host_tenant_id=self._host_tenant_id,
                task_id=task.task_id,
            )
        except HostTenantRefused:
            return RootExecutionLaunchResult(disposition=RootExecutionLaunchDisposition.DENIED)
        return await super(TenantBoundHostTaskExecution, self).launch_root_execution(task, launch)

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
        refuse_foreign_host_tenant(
            task_tenant_id=task.tenant_id,
            host_tenant_id=self._host_tenant_id,
            task_id=task.task_id,
        )
        # ``slots=True`` rebuilds the class, so the zero-argument ``super()`` cannot be used.
        return await super(TenantBoundHostTaskExecution, self).execute(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
            resume_checkpoint=resume_checkpoint,
            restore_existing_execution=restore_existing_execution,
        )
