# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from dataclasses import dataclass

from fastapi import APIRouter, Depends, FastAPI, HTTPException, status
from intergrax.applications._shared.host_tenant_gate import HostTenantRefused
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.http_auth.harness_auth import (
    HarnessAuthenticatedPrincipal,
    require_harness_auth,
    require_harness_authenticated_principal,
    resolve_harness_authenticated_principal,
)
from intergrax.http_auth.harness_principal import (
    harness_principal_to_request_identity,
    reject_identity_assertion_conflicts,
)
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.task.task import Task, TaskContext

from research_application.serving.schemas import ResearchRunRequestV1, ResearchRunResponseV1


@dataclass
class ResearchRunService:
    host_execution: HostTaskExecutionPort

    @classmethod
    def from_host_execution(
        cls,
        host_execution: HostTaskExecutionPort,
    ) -> ResearchRunService:
        return cls(host_execution=host_execution)

    async def run_pipeline(
        self,
        body: ResearchRunRequestV1,
        *,
        authenticated_principal: HarnessAuthenticatedPrincipal | None = None,
    ) -> ResearchRunResponseV1:
        canonical: RequestIdentity | None = None
        if authenticated_principal is not None:
            canonical = harness_principal_to_request_identity(authenticated_principal)
            reject_identity_assertion_conflicts(
                canonical=canonical,
                asserted_tenant_id=body.tenant_id,
                asserted_user_id=body.user_id,
            )
            tenant_id = canonical.tenant_id
            user_id = canonical.user_id or body.user_id
        else:
            if authenticated_principal is None and not body.tenant_id.strip():
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="tenant_id_required",
                )
            tenant_id = body.tenant_id
            user_id = body.user_id

        task = Task(
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=body.session_id,
            message=body.message,
            context=TaskContext(
                capability="research.pipeline",
                intent="research_summarize",
            ),
            canonical_identity=canonical,
        )
        result = await self.host_execution.execute(task)
        return ResearchRunResponseV1(
            task_id=result.task_id,
            run_id=result.run_id,
            state=result.state.value,
            answer=result.answer,
            graph_id=result.metadata.get("graph_id"),
            agent_ids=list(result.metadata.get("agent_ids") or []),
        )


def mount_research_routes(
    app: FastAPI,
    *,
    host_execution: HostTaskExecutionPort,
    prefix: str = "/v1/research",
    require_authenticated_principal: bool = False,
) -> ResearchRunService:
    service = ResearchRunService.from_host_execution(host_execution)
    router = APIRouter(prefix=prefix, tags=["research"])

    @router.post("/run", response_model=ResearchRunResponseV1)
    async def research_run(
        body: ResearchRunRequestV1,
        _: None = Depends(require_harness_auth),
        authenticated_principal: HarnessAuthenticatedPrincipal | None = Depends(
            resolve_harness_authenticated_principal
        ),
    ) -> ResearchRunResponseV1:
        if require_authenticated_principal:
            require_harness_authenticated_principal(authenticated_principal)
        try:
            return await service.run_pipeline(
                body,
                authenticated_principal=authenticated_principal,
            )
        except (HTTPException, HostTenantRefused):
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"research_pipeline_error: {exc.__class__.__name__}",
            ) from exc

    app.include_router(router)
    return service
