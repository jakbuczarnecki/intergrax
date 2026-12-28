# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""FastAPI integration aligned with :mod:`intergrax.fastapi_core.runs`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

from fastapi import APIRouter, Depends, FastAPI, HTTPException, status
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.run_trace_store import RunTraceWriter
from intergrax.fastapi_core.context import RequestContext, get_request_context
from intergrax.http_auth.harness_principal import (
    api_key_service_harness_principal,
    harness_principal_to_request_identity,
)
from intergrax.runtime.execution.agent_runtime_io import RuntimeAnswer
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.policy.data_compliance_policy import DataCompliancePolicy
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task

from legal.legal_agent import LegalAgent
from legal_application.serving.runtime_bridge import LegalApiV1RuntimeMapper
from legal_application.serving.schemas import (
    LegalChatRequestV1,
    LegalChatResponseV1,
)

LegalIdentitySource = Literal["body_or_context", "context_only"]


class LegalAgentService(Protocol):
    """HTTP-facing orchestration for legal chat."""

    async def run_legal_chat(
        self,
        body: LegalChatRequestV1,
        http_ctx: RequestContext,
    ) -> LegalChatResponseV1: ...


@dataclass(frozen=True)
class LegalAgentServingConfig:
    """Read-only registry projection consumed by the Legal HTTP surface."""

    registry: AgentRegistryRead
    default_agent_id: str
    host_execution: HostTaskExecutionPort = field(repr=False)
    identity_source: LegalIdentitySource = "body_or_context"
    trace_store: RunTraceWriter | None = None

    def __post_init__(self) -> None:
        if not self.registry.has(self.default_agent_id):
            raise ValueError(
                f"default_agent_id {self.default_agent_id!r} not in registry: {self.registry.list_agent_ids()!r}"
            )


@dataclass
class DefaultLegalAgentService:
    """Validate identity, drive canonical host execution, map responses."""

    config: LegalAgentServingConfig
    mapper: LegalApiV1RuntimeMapper = field(default_factory=LegalApiV1RuntimeMapper)

    def _data_compliance_for_task(self, task: Task) -> DataCompliancePolicy:
        agent = self.config.registry.get(task.agent_id or self.config.default_agent_id)
        if isinstance(agent, LegalAgent):
            return agent.data_compliance_policy
        return DataCompliancePolicy()

    async def run_legal_chat(
        self,
        body: LegalChatRequestV1,
        http_ctx: RequestContext,
    ) -> LegalChatResponseV1:
        tenant, user = self._resolve_identity(body, http_ctx)
        canonical = self._verified_identity(body, http_ctx)
        if canonical is not None:
            tenant, user = canonical.tenant_id, canonical.user_id or user

        task = self.mapper.to_task(
            body,
            http_context=http_ctx,
            default_agent_id=self.config.default_agent_id,
            tenant_id=tenant,
            user_id=user,
            capability="legal.contract_review",
            canonical_identity=canonical,
        )

        try:
            result = await self.config.host_execution.execute(task)
            answer = RuntimeAnswer(
                run_id=result.run_id,
                answer=result.answer,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"runtime_error: {exc.__class__.__name__}",
            ) from exc

        return self.mapper.to_legal_chat_response(
            answer,
            http_context=http_ctx,
            include_trace=body.include_trace,
            data_compliance=self._data_compliance_for_task(task),
        )

    def _verified_identity(
        self,
        body: LegalChatRequestV1,
        http_ctx: RequestContext,
    ) -> RequestIdentity | None:
        """The authenticated caller, or ``None`` without both an authenticated tenant and user.

        A body value that differs from an authenticated one is refused, and so is an authenticated caller
        without a tenant, who would otherwise choose one in the body. ``AuthContext`` does not say how
        the caller authenticated, so every caller is a service principal, never a human approver.
        """
        auth = http_ctx.auth
        if auth is None or not auth.is_authenticated:
            return None
        if not auth.tenant_id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="authenticated principal has no tenant.")
        for name, verified, asserted in (
            ("tenant_id", auth.tenant_id, body.tenant_id),
            ("user_id", auth.user_id, body.user_id),
        ):
            if verified and asserted is not None and asserted != verified:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"{name} in request body conflicts with authenticated principal.",
                )
        if not auth.user_id:
            return None
        return harness_principal_to_request_identity(
            api_key_service_harness_principal(tenant_id=auth.tenant_id, service_id=auth.user_id)
        )

    def _resolve_identity(
        self,
        body: LegalChatRequestV1,
        http_ctx: RequestContext,
    ) -> tuple[str, str]:
        if self.config.identity_source == "context_only":
            tenant = http_ctx.tenant_id
            user = http_ctx.user_id
            if not tenant or not user:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail=(
                        "tenant_id and user_id must be set on RequestContext "
                        "(configure AuthProvider / JWT or API key on the app)."
                    ),
                )
            if body.tenant_id is not None and body.tenant_id != tenant:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="tenant_id in request body conflicts with authenticated RequestContext.",
                )
            if body.user_id is not None and body.user_id != user:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="user_id in request body conflicts with authenticated RequestContext.",
                )
        else:
            tenant = body.tenant_id or http_ctx.tenant_id
            user = body.user_id or http_ctx.user_id
            if not tenant:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="tenant_id is required (body.tenant_id or authenticated RequestContext).",
                )
            if not user:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="user_id is required (body.user_id or authenticated RequestContext).",
                )
        return tenant, user


LegalAgentServingFacade = DefaultLegalAgentService

legal_agent_router = APIRouter(tags=["legal-agent"])


@legal_agent_router.post(
    "/chat",
    response_model=LegalChatResponseV1,
    status_code=status.HTTP_200_OK,
    summary="Run legal agent turn",
)
async def legal_chat(
    body: LegalChatRequestV1,
    http_ctx: RequestContext = Depends(get_request_context),
    service: LegalAgentService = Depends(),
) -> LegalChatResponseV1:
    return await service.run_legal_chat(body, http_ctx)


def create_legal_agent_router(
    *,
    service: LegalAgentService,
    prefix: str = "/v1/legal",
) -> APIRouter:
    router = APIRouter(prefix=prefix, tags=["legal-agent"])

    def _service_dep() -> LegalAgentService:
        return service

    @router.post(
        "/chat",
        response_model=LegalChatResponseV1,
        status_code=status.HTTP_200_OK,
        summary="Run legal agent turn",
    )
    async def _legal_chat(
        body: LegalChatRequestV1,
        http_ctx: RequestContext = Depends(get_request_context),
        svc: LegalAgentService = Depends(_service_dep),
    ) -> LegalChatResponseV1:
        return await svc.run_legal_chat(body, http_ctx)

    return router


def mount_legal_agent_routes(
    app: FastAPI,
    *,
    registry: AgentRegistryRead,
    default_agent_id: str,
    prefix: str = "/v1/legal",
    mapper: LegalApiV1RuntimeMapper | None = None,
    identity_source: LegalIdentitySource = "body_or_context",
    trace_store: RunTraceWriter | None = None,
    host_execution: HostTaskExecutionPort,
) -> DefaultLegalAgentService:
    """Register legal routes on ``app`` via ``dependency_overrides``.

    Production hosts must pass the active ``MaterializedRegistryProjection.agent_registry``
    (or equivalent canonical projection read surface); local registry assembly is forbidden.
    """
    config = LegalAgentServingConfig(
        registry=registry,
        default_agent_id=default_agent_id,
        identity_source=identity_source,
        trace_store=trace_store,
        host_execution=host_execution,
    )

    svc = DefaultLegalAgentService(
        config=config,
        mapper=mapper or LegalApiV1RuntimeMapper(),
    )
    app.dependency_overrides[LegalAgentService] = lambda: svc
    app.include_router(legal_agent_router, prefix=prefix)
    return svc
