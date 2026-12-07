"""Authenticated principal of the HTTP request currently being served (never minted or defaulted)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextvars import ContextVar

from fastapi import Request
from intergrax.fastapi_core.context import get_request_context

_serving_request: ContextVar[Request | None] = ContextVar("lkw_serving_request", default=None)


async def bind_request_principal(request: Request) -> AsyncIterator[None]:
    """App-level dependency; the principal is read lazily, after authentication ran."""
    token = _serving_request.set(request)
    try:
        yield
    finally:
        _serving_request.reset(token)


def current_request_principal_id() -> str | None:
    request = _serving_request.get()
    if request is None:
        return None
    return (get_request_context(request).user_id or "").strip() or None
