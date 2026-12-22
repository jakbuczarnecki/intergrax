# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request, status
from intergrax.applications._shared.run_route_identity import resolve_verified_run_tenant
from intergrax.fastapi_core.errors.untrusted_task_state import is_untrusted_task_state
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_metadata_bridge import refuse_untrusted_caller_metadata
from pydantic import BaseModel, Field


class IntergraxAssistantRunRequestV1(BaseModel):
    tenant_id: str = Field(min_length=1, pattern=r"\S")
    user_id: str = "lab-user"
    session_id: str | None = None
    message: str = Field(min_length=1)
    capability: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IntergraxAssistantRunResponseV1(BaseModel):
    task_id: str
    run_id: str | None = None
    state: str
    answer: str = ""
    agent_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass
class IntergraxAssistantRunService:
    host_execution: HostTaskExecutionPort

    @classmethod
    def from_host_execution(
        cls,
        host_execution: HostTaskExecutionPort,
    ) -> IntergraxAssistantRunService:
        return cls(host_execution=host_execution)

    async def run_task(self, body: IntergraxAssistantRunRequestV1) -> IntergraxAssistantRunResponseV1:
        task = Task(
            tenant_id=body.tenant_id,
            user_id=body.user_id,
            session_id=body.session_id,
            message=body.message,
            context=TaskContext(capability=body.capability),
            metadata=refuse_untrusted_caller_metadata(body.metadata),
        )
        result = await self.host_execution.execute(task)
        return IntergraxAssistantRunResponseV1(
            task_id=result.task_id,
            run_id=result.run_id,
            state=result.state.value,
            answer=result.answer,
            agent_id=result.agent_id,
            metadata=dict(result.metadata),
        )


def mount_intergrax_assistant_routes(
    app: FastAPI,
    *,
    host_execution: HostTaskExecutionPort,
    registry: AgentRegistryRead,
    prefix: str = "/v1/intergrax_assistant",
    require_authenticated_principal: bool = False,
) -> IntergraxAssistantRunService:
    service = IntergraxAssistantRunService.from_host_execution(host_execution)
    router = APIRouter(prefix=prefix, tags=["intergrax_assistant"])

    @router.post("/run", response_model=IntergraxAssistantRunResponseV1)
    async def run_agent(request: Request, body: IntergraxAssistantRunRequestV1) -> IntergraxAssistantRunResponseV1:
        if require_authenticated_principal:
            asserted = body.tenant_id if "tenant_id" in body.model_fields_set else None
            tenant_id = resolve_verified_run_tenant(request, asserted_tenant_id=asserted)
            body = body.model_copy(update={"tenant_id": tenant_id})
        try:
            return await service.run_task(body)
        except Exception as exc:
            if is_untrusted_task_state(exc):
                raise
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"run_error: {exc.__class__.__name__}",
            ) from exc

    @router.get("/agents")
    async def list_agents() -> dict[str, list[dict[str, object]]]:
        agents: list[dict[str, object]] = []
        for agent_id in registry.list_agent_ids():
            contract = registry.get(agent_id).get_contract()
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
