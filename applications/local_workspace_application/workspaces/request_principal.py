"""Originating principal of LKW sync/intake work (never minted, no code default).

HTTP: the authenticated user. Only when the host configures no HTTP auth mechanism at all, the
operator-declared ``LOCAL_WORKSPACE_LOCAL_PRINCIPAL_ID`` applies instead. Non-HTTP producers
(for example the Slack companion) use that operator-declared principal. Unset means refused.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from contextvars import ContextVar

from fastapi import Request
from intergrax.fastapi_core.context import get_request_context

LOCAL_PRINCIPAL_ENV = "LOCAL_WORKSPACE_LOCAL_PRINCIPAL_ID"
PRINCIPAL_REQUIRED_ERROR = (
    f"originating_principal_required: authenticate the request, or set {LOCAL_PRINCIPAL_ENV} "
    "(hosts without HTTP auth and non-HTTP producers only)"
)

_serving_request: ContextVar[tuple[Request, str | None] | None] = ContextVar("lkw_serving_request", default=None)


def build_request_principal_binding(
    *, auth_configured: bool, local_principal_id: str
) -> Callable[[Request], AsyncIterator[None]]:
    """App-level dependency; the principal is read lazily, after authentication ran."""
    local = None if auth_configured else local_principal_id.strip() or None

    async def _bind(request: Request) -> AsyncIterator[None]:
        token = _serving_request.set((request, local))
        try:
            yield
        finally:
            _serving_request.reset(token)

    return _bind


def current_request_principal_id() -> str | None:
    bound = _serving_request.get()
    if bound is None:
        return os.environ.get(LOCAL_PRINCIPAL_ENV, "").strip() or None
    request, local = bound
    return (get_request_context(request).user_id or "").strip() or local
