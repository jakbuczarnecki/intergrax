# © Artur Czarnecki. All rights reserved.

"""HTTP mapping of the host tenant refusal for routes that let it through."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from intergrax.applications._shared.host_tenant_gate import HOST_TENANT_MISMATCH, HostTenantRefused


async def _answer_refusal(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=403, content={"detail": HOST_TENANT_MISMATCH})


def register_host_tenant_refusal(app: FastAPI) -> None:
    app.add_exception_handler(HostTenantRefused, _answer_refusal)
