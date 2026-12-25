# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, status
from intergrax.applications._shared.run_route_identity import resolve_verified_run_tenant
from intergrax.applications._shared.task_intake import (
    apply_long_running_enabled,
    apply_orchestration_graph_id,
)
from intergrax.fastapi_core.errors.untrusted_task_state import is_untrusted_task_state
from intergrax.http_auth.harness_auth import require_harness_api_key
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_metadata_bridge import refuse_untrusted_caller_metadata
from pydantic import BaseModel, Field

from lab_application.host.run_tenant_gate import LabHostTenantRefused


class LabRunRequestV1(BaseModel):
    tenant_id: str = Field(min_length=1, pattern=r"\S")
    user_id: str = "lab-user"
    session_id: str | None = None
    message: str = Field(min_length=1)
    capability: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    graph_id: str | None = None
    long_running: bool = False


class LabRunResponseV1(BaseModel):
    task_id: str
    run_id: str | None = None
    state: str
    answer: str = ""
    agent_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass
class LabRunService:
    host_execution: HostTaskExecutionPort
    task_enricher: Callable[[Task], Task] | None = None

    @classmethod
    def from_host_execution(
        cls,
        host_execution: HostTaskExecutionPort,
        *,
        task_enricher: Callable[[Task], Task] | None = None,
    ) -> LabRunService:
        return cls(
            host_execution=host_execution,
            task_enricher=task_enricher,
        )

    async def run_task(self, body: LabRunRequestV1) -> LabRunResponseV1:
        task = Task(
            tenant_id=body.tenant_id,
            user_id=body.user_id,
            session_id=body.session_id,
            message=body.message,
            context=TaskContext(capability=body.capability),
            metadata=refuse_untrusted_caller_metadata(body.metadata),
        )
        task = apply_long_running_enabled(
            task,
            enabled=body.long_running,
            checkpoint_on_pause=True,
        )
        task = apply_orchestration_graph_id(task, body.graph_id)
        if self.task_enricher is not None:
            task = self.task_enricher(task)
        result = await self.host_execution.execute(task)
        return LabRunResponseV1(
            task_id=result.task_id,
            run_id=result.run_id,
            state=result.state.value,
            answer=result.answer,
            agent_id=result.agent_id,
            metadata=dict(result.metadata),
        )


def mount_lab_routes(
    app: FastAPI,
    *,
    host_execution: HostTaskExecutionPort,
    registry: AgentRegistryRead,
    prefix: str = "/v1/lab",
    task_enricher: Callable[[Task], Task] | None = None,
    require_authenticated_principal: bool = False,
) -> LabRunService:
    service = LabRunService.from_host_execution(
        host_execution,
        task_enricher=task_enricher,
    )
    router = APIRouter(
        prefix=prefix,
        tags=["lab"],
        dependencies=[Depends(require_harness_api_key)],
    )

    @router.post("/run", response_model=LabRunResponseV1)
    async def lab_run(request: Request, body: LabRunRequestV1) -> LabRunResponseV1:
        if require_authenticated_principal:
            asserted = body.tenant_id if "tenant_id" in body.model_fields_set else None
            tenant_id = resolve_verified_run_tenant(request, asserted_tenant_id=asserted)
            body = body.model_copy(update={"tenant_id": tenant_id})
        try:
            return await service.run_task(body)
        except LabHostTenantRefused:
            raise
        except Exception as exc:
            if is_untrusted_task_state(exc):
                raise
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"lab_run_error: {exc.__class__.__name__}",
            ) from exc

    @router.get("/integrations/docling/health")
    async def docling_server_health() -> dict[str, object]:
        from intergrax.integrations.contracts.document_parser_settings import DocumentParserMode
        from intergrax.integrations.providers.document_parser.docling.config import DoclingIntegrationConfig
        from intergrax.integrations.providers.document_parser.docling.opens import check_docling_server_health

        config = DoclingIntegrationConfig.from_env()
        if config.mode is not DocumentParserMode.SERVER:
            return {
                "ok": config.mode is DocumentParserMode.LOCAL,
                "mode": config.mode.value,
                "detail": "server health applies only when INTERGRAX_DOCLING_MODE=server",
            }
        return check_docling_server_health(config)

    @router.get("/agents")
    async def lab_agents() -> dict[str, list[dict[str, object]]]:
        agents: list[dict[str, object]] = []
        for agent_id in registry.list_agent_ids():
            agent = registry.get(agent_id)
            contract = agent.get_contract()
            agents.append(
                {
                    "agent_id": contract.id,
                    "name": contract.name,
                    "capabilities": list(contract.capabilities),
                }
            )
        return {"agents": agents}

    app.include_router(router)
    return service
