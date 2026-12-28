# © Artur Czarnecki. All rights reserved.

"""API v1: one ``POST`` route per catalog operation, generated from the catalog."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from agents.scenario_factory.services import MAX_INPUT_BYTES, SfxError, SfxServiceLayer
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from intergrax.http_auth.harness_auth import HarnessAuthState
from starlette.concurrency import run_in_threadpool

from scenario_studio_application.serving.door import (
    authenticate,
    error_body,
    error_status,
    invoke,
    request_context,
    require_host_tenant,
)

API_PREFIX = "/v1/sfx"


def route_path(operation_id: str) -> str:
    return f"{API_PREFIX}/{operation_id.removeprefix('sfx.')}"


async def _read_bounded(request: Request) -> bytes:
    """At most one byte over the limit, so the service layer refuses oversized input."""
    content = bytearray()
    async for chunk in request.stream():
        content += chunk
        if len(content) > MAX_INPUT_BYTES:
            return bytes(content[: MAX_INPUT_BYTES + 1])
    return bytes(content)


def _endpoint(
    layer: SfxServiceLayer, operation_id: str, harness_auth: HarnessAuthState, host_tenant_id: str
) -> Callable[..., Awaitable[JSONResponse]]:
    async def endpoint(
        request: Request, mode: str = "MANUAL", level: str | None = None, workspace: str | None = None
    ) -> JSONResponse:
        headers = request.headers
        x_api_key = headers.get("x-api-key")
        authorization = headers.get("authorization")
        try:
            principal = await run_in_threadpool(
                authenticate, harness_auth, x_api_key=x_api_key, authorization=authorization
            )
            context = request_context(
                principal,
                door="STUDIO",
                host_tenant_id=host_tenant_id,
                mode=mode,
                level=level,
                workspace=workspace,
            )
            content = await _read_bounded(request)
            body = await run_in_threadpool(invoke, layer, operation_id, content, context)
        except SfxError as error:
            return JSONResponse(error_body(error), status_code=error_status(error))
        return JSONResponse(body)

    return endpoint


def register_sfx_routes(
    app: FastAPI, layer: SfxServiceLayer, harness_auth: HarnessAuthState, *, host_tenant_id: str
) -> None:
    require_host_tenant(host_tenant_id)
    for operation in layer.catalog.operations:
        app.add_api_route(
            route_path(operation.operation_id),
            _endpoint(layer, operation.operation_id, harness_auth, host_tenant_id),
            methods=["POST"],
            operation_id=operation.operation_id,
            summary=f"{operation.operation_id} ({operation.level})",
            tags=["sfx"],
            openapi_extra={
                "x-sfx-authority-level": operation.level,
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"type": "object"}}},
                },
            },
        )
