# © Artur Czarnecki. All rights reserved.

"""HTTP mapping of the host tenant refusal for routes that let it through."""

from __future__ import annotations

from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.responses import JSONResponse

from intergrax.fastapi_core.context import RequestContext
from intergrax.fastapi_core.execution.adapters.adapter import ExecutionAdapter
from intergrax.fastapi_core.runs.default_service import DefaultRunService
from intergrax.fastapi_core.runs.models import CreateRunRequest, RunResponse
from intergrax.fastapi_core.runs.store_base import RunStore
from intergrax.runtime.task.host_tenant_gate import (
    HOST_TENANT_MISMATCH,
    HostTenantRefused,
    refuse_foreign_host_tenant,
)


class TenantBoundRunService(DefaultRunService):
    """``/runs`` admission of a host: no run record is made for another tenant."""

    def __init__(self, store: RunStore, execution_adapter: ExecutionAdapter, *, host_tenant_id: str) -> None:
        super().__init__(store, execution_adapter)
        self._host_tenant_id = host_tenant_id.strip()

    def create_run(
        self,
        context: RequestContext,
        background_tasks: BackgroundTasks,
        *,
        create_request: CreateRunRequest | None = None,
    ) -> RunResponse:
        refuse_foreign_host_tenant(
            task_tenant_id=context.tenant_id or "",
            host_tenant_id=self._host_tenant_id,
            task_id=context.request_id,
        )
        return super().create_run(context, background_tasks, create_request=create_request)


async def _answer_refusal(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=403, content={"detail": HOST_TENANT_MISMATCH})


def register_host_tenant_refusal(app: FastAPI) -> None:
    app.add_exception_handler(HostTenantRefused, _answer_refusal)
