# © Artur Czarnecki. All rights reserved.

"""A lab host composed for a tenant runs only that tenant's tasks (AFS-W7-10, EX-D4-04)."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from intergrax.applications._shared.host_tenant_gate import HostTenantRefused, refuse_foreign_host_tenant
from intergrax.contracts.execution_identity import AttemptId, ExecutionId, RunId
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.task.task import Task, TaskResult


class LabHostTenantRefused(HostTenantRefused):
    """A task of another tenant; the message never names the host's tenant."""


async def _answer_refusal(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=403, content={"detail": "lab_host_tenant_mismatch"})


def register_lab_host_tenant_refusal(app: FastAPI) -> None:
    """One mapping of the refusal to 403 for every lab route that lets it through."""
    app.add_exception_handler(LabHostTenantRefused, _answer_refusal)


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
        refuse_foreign_host_tenant(
            task_tenant_id=task.tenant_id,
            host_tenant_id=self._tenant_id,
            task_id=task.task_id,
            code="lab_host_tenant_mismatch",
            refusal=LabHostTenantRefused,
        )
        return await self._inner.execute(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
            resume_checkpoint=resume_checkpoint,
            restore_existing_execution=restore_existing_execution,
        )
