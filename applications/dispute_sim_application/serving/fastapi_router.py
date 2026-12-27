# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from dataclasses import dataclass

from fastapi import APIRouter, FastAPI, HTTPException, Request, status
from intergrax.applications._shared.host_tenant_gate import HostTenantRefused
from intergrax.fastapi_core.context import get_request_context
from intergrax.fastapi_core.errors.untrusted_task_state import is_untrusted_task_state
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_metadata_bridge import refuse_untrusted_caller_metadata

from dispute_sim_application.host.settings import DisputeSimIdentitySource
from dispute_sim_application.serving.schemas import DisputeSimRunRequestV1, DisputeSimRunResponseV1


@dataclass
class DisputeSimRunService:
    host_execution: HostTaskExecutionPort
    default_agent_id: str

    @classmethod
    def from_host_execution(
        cls,
        host_execution: HostTaskExecutionPort,
        *,
        default_agent_id: str,
    ) -> DisputeSimRunService:
        return cls(
            host_execution=host_execution,
            default_agent_id=default_agent_id,
        )

    async def run_task(self, body: DisputeSimRunRequestV1) -> DisputeSimRunResponseV1:
        if body.tenant_id is None:
            raise ValueError("tenant_id is required")
        task = Task(
            tenant_id=body.tenant_id,
            user_id=body.user_id,
            session_id=body.session_id,
            message=body.message,
            context=TaskContext(capability=body.capability or "dispute.intake"),
            metadata=refuse_untrusted_caller_metadata(body.metadata),
        )
        result = await self.host_execution.execute(task)
        return DisputeSimRunResponseV1(
            task_id=result.task_id,
            run_id=result.run_id,
            state=result.state.value,
            answer=result.answer,
            agent_id=result.agent_id,
            metadata=dict(result.metadata),
        )


def _resolve_tenant_id(
    request: Request,
    *,
    body_tenant_id: str | None,
    identity_source: DisputeSimIdentitySource,
) -> str:
    """The authenticated RequestContext tenant wins; a tenant is never defaulted."""
    try:
        authenticated = get_request_context(request).tenant_id
    except RuntimeError:
        authenticated = None
    if authenticated:
        if body_tenant_id is not None and body_tenant_id != authenticated:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="tenant_id in request body conflicts with authenticated RequestContext.",
            )
        return authenticated
    if identity_source == "context_only":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="tenant_id must be set on RequestContext (configure API key authentication).",
        )
    if body_tenant_id is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="tenant_id is required (body.tenant_id or authenticated RequestContext).",
        )
    return body_tenant_id


def mount_dispute_sim_routes(
    app: FastAPI,
    *,
    host_execution: HostTaskExecutionPort,
    registry: AgentRegistryRead,
    prefix: str = "/v1/dispute_sim",
    default_agent_id: str = "echo",
    identity_source: DisputeSimIdentitySource = "body_or_context",
) -> DisputeSimRunService:
    service = DisputeSimRunService.from_host_execution(
        host_execution,
        default_agent_id=default_agent_id,
    )
    router = APIRouter(prefix=prefix, tags=["dispute_sim"])

    @router.post("/run", response_model=DisputeSimRunResponseV1)
    async def run_agent(request: Request, body: DisputeSimRunRequestV1) -> DisputeSimRunResponseV1:
        tenant_id = _resolve_tenant_id(request, body_tenant_id=body.tenant_id, identity_source=identity_source)
        try:
            return await service.run_task(body.model_copy(update={"tenant_id": tenant_id}))
        except Exception as exc:
            if is_untrusted_task_state(exc) or isinstance(exc, HostTenantRefused):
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
