# © Artur Czarnecki. All rights reserved.

"""Checkpoint introspection HTTP API for product hosts (AUDIT-IDEAL-8.2)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from intergrax.applications._shared.harness_auth import (
    require_harness_api_key,
    resolve_harness_auth_state_from_app,
    resolve_harness_authenticated_principal,
)
from intergrax.applications._shared.harness_principal import HarnessAuthenticatedPrincipal
from intergrax.debug.progress_service import TaskProgressService
from intergrax.fastapi_core.context import get_request_context
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointReader


def _principal_tenant_id(request: Request, principal: HarnessAuthenticatedPrincipal | None) -> str | None:
    """Tenant the harness credential is bound to; an API key without a configured tenant carries none."""
    if principal is None:
        return None
    if principal.auth_mode == "api_key":
        state = resolve_harness_auth_state_from_app(request.app)
        if state is None or state.api_key_principal_tenant_id is None:
            return None
    return principal.tenant_id


def _resolve_tenant_id(
    request: Request,
    query_tenant_id: str | None,
    *,
    principal: HarnessAuthenticatedPrincipal | None,
    fails_closed: bool,
) -> str:
    """The authenticated tenant wins; a tenant is never defaulted."""
    try:
        context_tenant = get_request_context(request).tenant_id
    except RuntimeError:
        context_tenant = None
    principal_tenant = _principal_tenant_id(request, principal)
    if principal_tenant and context_tenant and principal_tenant != context_tenant:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="harness principal tenant conflicts with authenticated RequestContext.",
        )
    authenticated = principal_tenant or context_tenant
    if authenticated:
        if query_tenant_id is not None and query_tenant_id != authenticated:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="tenant_id in query conflicts with the authenticated tenant.",
            )
        return authenticated
    if fails_closed:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="authenticated_tenant_required",
        )
    if query_tenant_id is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="tenant_id is required (query tenant_id or authenticated RequestContext).",
        )
    return query_tenant_id


def create_checkpoint_introspection_router(
    checkpoint_reader: TaskCheckpointReader,
    *,
    enabled: bool = True,
    prefix: str = "/v1/tasks",
    fails_closed: bool = True,
) -> APIRouter:
    """Read-only checkpoint/progress introspection beyond lab debug surfaces.

    With ``fails_closed`` (the default for this product surface) only an authenticated tenant is
    read; local development passes ``False`` to name the tenant in the query.
    """
    router = APIRouter(
        prefix=prefix,
        tags=["harness-checkpoints"],
        dependencies=[Depends(require_harness_api_key)],
    )
    service = TaskProgressService(checkpoint_reader)

    @router.get("/{task_id}/checkpoints")
    def list_checkpoints(
        task_id: str,
        request: Request,
        tenant_id: str | None = Query(default=None, min_length=1, pattern=r"\S"),
        principal: HarnessAuthenticatedPrincipal | None = Depends(resolve_harness_authenticated_principal),
    ) -> dict[str, object]:
        if not enabled:
            raise HTTPException(status_code=404, detail="checkpoint introspection disabled")
        resolved = _resolve_tenant_id(request, tenant_id, principal=principal, fails_closed=fails_closed)
        progress = service.get_progress(task_id, resolved)
        return progress.model_dump()

    return router
