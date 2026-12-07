# © Artur Czarnecki. All rights reserved.

"""Checkpoint introspection HTTP API for product hosts (AUDIT-IDEAL-8.2)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from intergrax.applications._shared.harness_auth import require_harness_api_key
from intergrax.debug.progress_service import TaskProgressService
from intergrax.fastapi_core.context import get_request_context
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointReader


def _resolve_tenant_id(request: Request, query_tenant_id: str | None) -> str:
    """The authenticated RequestContext tenant wins; a tenant is never defaulted."""
    try:
        authenticated = get_request_context(request).tenant_id
    except RuntimeError:
        authenticated = None
    if authenticated:
        if query_tenant_id is not None and query_tenant_id != authenticated:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="tenant_id in query conflicts with authenticated RequestContext.",
            )
        return authenticated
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
) -> APIRouter:
    """Read-only checkpoint/progress introspection beyond lab debug surfaces."""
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
    ) -> dict[str, object]:
        if not enabled:
            raise HTTPException(status_code=404, detail="checkpoint introspection disabled")
        progress = service.get_progress(task_id, _resolve_tenant_id(request, tenant_id))
        return progress.model_dump()

    return router
