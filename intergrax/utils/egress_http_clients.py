# © Artur Czarnecki. All rights reserved.

"""The one place intergrax constructs ``httpx`` clients: every request passes the egress guard.

``assert_outbound_egress_permitted`` refuses outbound HTTP for a handler declared without external
side effects. The refusal only holds if every client checks it, so intergrax code builds clients
through :func:`build_egress_client` / :func:`build_egress_async_client`; an architecture test bans a
bare ``httpx.Client`` / ``httpx.AsyncClient`` construction elsewhere. The check runs as a request
event hook, in the calling context, before any connection is opened.

The guard is a ``ContextVar``. ``asyncio.to_thread`` copies the context; a plain executor does not,
so thread hand-offs use :func:`submit_in_context` (``contextvars.copy_context``).
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable
from concurrent.futures import Executor, Future
from typing import Any

import httpx

from intergrax.contracts.background_egress_guard import assert_outbound_egress_permitted


def _guard_request(request: httpx.Request) -> None:
    assert_outbound_egress_permitted(str(request.url))


async def _guard_request_async(request: httpx.Request) -> None:
    assert_outbound_egress_permitted(str(request.url))


def _with_guard(kwargs: dict[str, Any], hook: Callable[..., Any]) -> dict[str, Any]:
    hooks = dict(kwargs.pop("event_hooks", None) or {})
    hooks["request"] = [hook, *hooks.get("request", ())]
    return {**kwargs, "event_hooks": hooks}


def build_egress_client(**kwargs: Any) -> httpx.Client:
    """``httpx.Client`` whose every request first passes the background egress guard."""
    return httpx.Client(**_with_guard(kwargs, _guard_request))


def build_egress_async_client(**kwargs: Any) -> httpx.AsyncClient:
    """``httpx.AsyncClient`` whose every request first passes the background egress guard."""
    return httpx.AsyncClient(**_with_guard(kwargs, _guard_request_async))


def submit_in_context[**P, T](
    executor: Executor,
    fn: Callable[P, T],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> Future[T]:
    """``executor.submit`` that runs ``fn`` in a copy of the caller's context (egress refusal included)."""
    context = contextvars.copy_context()
    return executor.submit(context.run, fn, *args, **kwargs)


__all__ = [
    "build_egress_async_client",
    "build_egress_client",
    "submit_in_context",
]
