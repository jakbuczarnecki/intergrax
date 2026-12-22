# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request, status
from intergrax.applications._shared.task_intake import apply_long_running_enabled
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.fastapi_core.context import get_request_context
from intergrax.runtime.events.persistence_contract import RuntimeEventPersistence
from intergrax.runtime.interactions.errors import HostNotAcceptingWorkError
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task, TaskContext, TaskResult
from intergrax.runtime.task.task_metadata_bridge import refuse_untrusted_caller_metadata

from local_workspace_application.host.source_scope_authority import (
    SOURCE_SCOPE_NOT_GRANTED,
    LkwSourceScopeNotGrantedError,
)
from local_workspace_application.host.task_executor import LocalWorkspaceTaskExecutor
from local_workspace_application.serving.proof_summary import attach_lkw_proof_summary_metadata
from local_workspace_application.serving.run_artifact_metadata import ensure_run_artifact_bundle_metadata
from local_workspace_application.serving.run_metadata import attach_lkw_evidence_metadata
from local_workspace_application.serving.runtime_event_metadata import attach_runtime_event_summary_metadata
from local_workspace_application.serving.schemas import LocalWorkspaceRunRequestV1, LocalWorkspaceRunResponseV1
from local_workspace_application.serving.tenant_authority import LkwTenantAuthority, lkw_request_identity


@dataclass
class LocalWorkspaceRunService:
    task_executor: LocalWorkspaceTaskExecutor
    default_agent_id: str
    runtime_event_persistence: RuntimeEventPersistence | None = None

    def build_response_metadata(
        self,
        result: TaskResult,
        *,
        capability: str,
        tenant_id: str,
    ) -> dict[str, Any]:
        """Response metadata of a finished run (evidence, event summary, artifact bundle, proof summary)."""
        metadata = dict(result.metadata)
        ensure_run_artifact_bundle_metadata(metadata, task_result=result)
        attach_lkw_evidence_metadata(metadata, task_result=result, capability=capability)
        attach_runtime_event_summary_metadata(
            metadata,
            task_result=result,
            runtime_event_persistence=self.runtime_event_persistence,
            tenant_id=tenant_id,
        )
        attach_lkw_proof_summary_metadata(metadata, capability=capability)
        return metadata

    async def run_task(
        self,
        body: LocalWorkspaceRunRequestV1,
        *,
        canonical_identity: RequestIdentity | None = None,
    ) -> LocalWorkspaceRunResponseV1:
        """Run ``body``; its identity fields are trusted, so HTTP callers bind them first.

        ``canonical_identity`` is the identity the route resolved from the host authority; it is never
        derived from the body here.
        """
        metadata = refuse_untrusted_caller_metadata(body.metadata)
        metadata["tenant_id"] = body.tenant_id
        task = Task(
            tenant_id=body.tenant_id,
            user_id=body.user_id,
            session_id=body.session_id,
            message=body.message,
            context=TaskContext(capability=body.capability or "local.workspace.search"),
            metadata=metadata,
            canonical_identity=canonical_identity,
        )
        # A run the autonomy ASK parks behind human approval (AFS-W3-22-P23) pauses on a durable task
        # checkpoint, which the control-plane ``/v1/tasks/{id}/resume`` route resumes; a run that never
        # pauses persists nothing.
        task = apply_long_running_enabled(task, enabled=True, checkpoint_on_pause=True)
        try:
            result = await self.task_executor.execute(task)
        except HostNotAcceptingWorkError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_id": exc.error_id, "message": exc.detail},
            ) from exc
        except LkwSourceScopeNotGrantedError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=SOURCE_SCOPE_NOT_GRANTED,
            ) from exc
        metadata = self.build_response_metadata(
            result,
            capability=body.capability or "local.workspace.search",
            tenant_id=task.tenant_id,
        )
        return LocalWorkspaceRunResponseV1(
            task_id=result.task_id,
            run_id=result.run_id,
            state=result.state.value,
            answer=result.answer,
            agent_id=result.agent_id,
            metadata=metadata,
        )


def bind_run_request_identity(
    request: Request,
    body: LocalWorkspaceRunRequestV1,
    *,
    host_bound_tenant_id: str | None,
    require_authenticated_principal: bool,
) -> tuple[LocalWorkspaceRunRequestV1, RequestIdentity]:
    """Bind the run to the host tenant authority (W-19); return the bound body and its canonical identity."""
    authority = LkwTenantAuthority(host_bound_tenant_id, require_authenticated_principal)
    tenant_id = authority.resolve(request, body.tenant_id)
    for asserted in (body.tenant_id, body.metadata.get("tenant_id", tenant_id)):
        if asserted != tenant_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="tenant_id_conflicts_with_authority",
            )
    try:
        context = get_request_context(request)
    except (AttributeError, RuntimeError):
        context = None
    verified_user = ((context.user_id if context else None) or "").strip()
    bound = body.model_copy(update={"tenant_id": tenant_id, "user_id": verified_user or body.user_id})
    return bound, lkw_request_identity(tenant_id, bound.user_id)


def mount_local_workspace_routes(
    app: FastAPI,
    *,
    task_executor: LocalWorkspaceTaskExecutor,
    registry: AgentRegistryRead,
    runtime_event_persistence: RuntimeEventPersistence | None = None,
    prefix: str = "/v1/local_workspace",
    default_agent_id: str = "local_search",
    host_bound_tenant_id: str | None = None,
    require_authenticated_principal: bool = False,
) -> LocalWorkspaceRunService:
    service = LocalWorkspaceRunService(
        task_executor=task_executor,
        default_agent_id=default_agent_id,
        runtime_event_persistence=runtime_event_persistence,
    )
    router = APIRouter(prefix=prefix, tags=["local_workspace"])

    @router.post("/run", response_model=LocalWorkspaceRunResponseV1)
    async def run_agent(request: Request, body: LocalWorkspaceRunRequestV1) -> LocalWorkspaceRunResponseV1:
        bound_body, identity = bind_run_request_identity(
            request,
            body,
            host_bound_tenant_id=host_bound_tenant_id,
            require_authenticated_principal=require_authenticated_principal,
        )
        return await service.run_task(bound_body, canonical_identity=identity)

    @router.get("/agents")
    async def list_agents() -> dict[str, list[dict[str, object]]]:
        agents: list[dict[str, object]] = []
        for contract in registry.list_contracts():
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
