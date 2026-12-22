# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Body, Depends, HTTPException, status

from intergrax.fastapi_core.auth.dependency import require_scope
from intergrax.fastapi_core.budget.dependency import require_budget
from intergrax.fastapi_core.context import RequestContext, get_request_context
from intergrax.fastapi_core.rate_limit.dependency import rate_limit
from intergrax.fastapi_core.rate_limit.keys import RateLimitKey
from intergrax.fastapi_core.runs.models import CreateRunRequest, RunResponse
from intergrax.fastapi_core.runs.service import RunService
from intergrax.fastapi_core.runs.state_machine import InvalidRunTransitionError

runs_router = APIRouter(prefix="/runs", tags=["runs"])


def _refuse_untrusted_task_payload(task_payload: object, context: RequestContext) -> None:
    """A serialized task from a caller: no runtime-owned state, no identity but the caller's own."""
    if not isinstance(task_payload, dict):
        raise HTTPException(status_code=422, detail="Run payload task must be an object")
    from intergrax.runtime.task.task import Task
    from intergrax.runtime.task.task_metadata_bridge import refuse_untrusted_serialized_task
    from intergrax.runtime.task.task_run_bridge import TaskIdentityMismatchError, require_task_identity

    try:
        task = Task.model_validate(task_payload)
        refuse_untrusted_serialized_task(task)
        require_task_identity(task, tenant_id=context.tenant_id, user_id=context.user_id)
    except TaskIdentityMismatchError as exc:
        raise HTTPException(
            status_code=403,
            detail="Run payload task identity does not match the authenticated caller",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="Run payload task is invalid or claims runtime-owned state",
        ) from exc


def _refuse_untrusted_payload_metadata(metadata: object) -> None:
    from intergrax.runtime.task.task_metadata_bridge import (
        UntrustedTaskStateError,
        refuse_untrusted_caller_metadata,
        refuse_untrusted_workspace_selection,
    )

    if metadata is None:
        return
    # Any other shape could still become a mapping downstream and skip the key checks.
    if not isinstance(metadata, dict):
        raise HTTPException(status_code=422, detail="Run payload metadata must be an object")
    try:
        refuse_untrusted_caller_metadata(metadata)
        refuse_untrusted_workspace_selection(metadata)
    except UntrustedTaskStateError as exc:
        raise HTTPException(status_code=422, detail="Run payload metadata claims runtime-owned state") from exc


@runs_router.post(
    "",
    response_model=RunResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_run(
    background_tasks: BackgroundTasks,
    request: CreateRunRequest = Body(...),
    context: RequestContext = Depends(get_request_context),
    service: RunService = Depends(),
    _: None = Depends(rate_limit(RateLimitKey.TENANT)),
    __=Depends(require_scope("runs:create")),
    ___=Depends(require_budget()),
) -> RunResponse:
    if "task" in request.payload:
        _refuse_untrusted_task_payload(request.payload["task"], context)
    else:
        _refuse_untrusted_payload_metadata(request.payload.get("metadata"))
    return service.create_run(context, background_tasks, create_request=request)


def _require_run_owner(service: RunService, run_id: str, context: RequestContext) -> None:
    """Another tenant, an unknown run and a run without an owner all answer the same 404."""
    if not context.tenant_id or service.get_run_owner_tenant(run_id) != context.tenant_id:
        raise HTTPException(status_code=404, detail="Run not found")


@runs_router.get(
    "/{run_id}",
    response_model=RunResponse,
)
def get_run(
    run_id: str,
    context: RequestContext = Depends(get_request_context),
    service: RunService = Depends(),
    __=Depends(require_scope("runs:read")),
) -> RunResponse:
    _require_run_owner(service, run_id, context)
    try:
        return service.get_run(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Run not found")


@runs_router.post(
    "/{run_id}/cancel",
    response_model=RunResponse,
)
def cancel_run(
    run_id: str,
    context: RequestContext = Depends(get_request_context),
    service: RunService = Depends(),
    __=Depends(require_scope("runs:cancel")),
) -> RunResponse:
    _require_run_owner(service, run_id, context)
    try:
        return service.cancel_run(run_id)
    except InvalidRunTransitionError as exc:
        raise HTTPException(status_code=409, detail="Run can no longer be cancelled") from exc
    except KeyError:
        raise HTTPException(status_code=404, detail="Run not found")
