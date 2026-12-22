# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Minimal lab FastAPI surface for :class:`~intergrax.applications.harness.app.HarnessApplication`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from fastapi import APIRouter, FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field

from intergrax.applications._shared.harness_host_composition import bootstrap_harness_host_platform
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime
from intergrax.applications._shared.identity_wiring import wire_application_identity
from intergrax.applications._shared.plugin_bootstrap import attach_plugin_shutdown
from intergrax.applications._shared.run_route_identity import resolve_run_route_tenant
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications._shared.workspace_cleanup_wiring import apply_factory_lifespans
from intergrax.contracts.execution_identity import mint_task_id
from intergrax.fastapi_core.errors.untrusted_task_state import register_untrusted_task_state_handler
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.interactions.task_executor import HostTaskExecutionExecutor
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_metadata_bridge import refuse_untrusted_caller_metadata


class HarnessRunRequestV1(BaseModel):
    tenant_id: str | None = None
    user_id: str = "lab-user"
    session_id: str | None = None
    message: str = Field(min_length=1)
    capability: str = Field(min_length=1)
    metadata: dict[str, object] = Field(default_factory=dict)


class HarnessRunResponseV1(BaseModel):
    task_id: str
    run_id: str | None = None
    state: str
    answer: str = ""
    agent_id: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


def mount_harness_routes(
    app: FastAPI,
    *,
    host_execution: HostTaskExecutionPort,
    registry: AgentRegistryRead,
    prefix: str,
    require_authenticated_principal: bool,
    task_enricher: Callable[[Task], Task] | None = None,
) -> None:
    task_executor = HostTaskExecutionExecutor(host_execution, task_enricher=task_enricher)
    register_untrusted_task_state_handler(app)
    router = APIRouter(prefix=prefix, tags=["harness"])

    @router.post("/run", response_model=HarnessRunResponseV1)
    async def run_agent(request: Request, body: HarnessRunRequestV1) -> HarnessRunResponseV1:
        tenant_id = resolve_run_route_tenant(
            request,
            asserted_tenant_id=body.tenant_id,
            require_authenticated_principal=require_authenticated_principal,
        )
        task = Task(
            task_id=mint_task_id(),
            tenant_id=tenant_id,
            user_id=body.user_id,
            session_id=body.session_id,
            message=body.message,
            context=TaskContext(capability=body.capability),
            metadata=refuse_untrusted_caller_metadata(body.metadata),
        )
        try:
            result = await task_executor.execute(task)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"run_error: {exc.__class__.__name__}",
            ) from exc
        return HarnessRunResponseV1(
            task_id=result.task_id,
            run_id=result.run_id,
            state=result.state.value,
            answer=result.answer,
            agent_id=result.agent_id,
            metadata=dict(result.metadata),
        )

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


def create_lab_fastapi_from_runtime(
    runtime: HarnessHostRuntime,
    *,
    route_prefix: str,
    mount_routes: bool = True,
) -> FastAPI:
    app = FastAPI(title=runtime.manifest.name)
    register_untrusted_task_state_handler(app)
    platform = bootstrap_harness_host_platform(
        runtime,
        trace_store=runtime.observability.trace_store,  # type: ignore[arg-type]
    )
    identity = wire_application_identity(
        app,
        runtime.environment.identity_profile,
        integration_profile=runtime.environment.integration_profile,
    )
    fails_closed = wiring_fails_closed(runtime.environment)
    if fails_closed:
        # A credential without a tenant of its own is refused instead of being bound to ``default``.
        app.state.harness_auth = replace(identity, tenant_required=True)
    if mount_routes:
        mount_harness_routes(
            app,
            host_execution=runtime.execution,
            registry=runtime.registry,
            prefix=route_prefix,
            require_authenticated_principal=fails_closed,
        )
    apply_factory_lifespans(app, runtime)
    attach_plugin_shutdown(app, platform.shutdown_callbacks)
    return app
