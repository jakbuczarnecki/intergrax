# © Artur Czarnecki. All rights reserved.

"""One answer to an unknown or repeated member on every door.

FastMCP compares the named arguments with the published parameters before the tool runs and answers
an unknown one in its own words. Here such members are taken out of the call and handed to the SFX
tool: a command tool adds them to the command again, an artifact tool refuses them. The call still
passes every platform gate, and a command is refused by the service layer as it is on the API.

The transport parses a call before anything here runs and keeps the last of two equal member names.
So the HTTP body is read again with the strict parser. A body that it refuses becomes the input of
the operation, which the service layer refuses with the code of the API.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any

import mcp.types as mt
from agents.scenario_factory.canonical import CanonicalizationError, parse_json_strict
from fastmcp import FastMCP
from fastmcp.server.dependencies import get_http_request
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import ToolResult

_NONE: Mapping[str, Any] = {}
_UNKNOWN: ContextVar[Mapping[str, Any]] = ContextVar("sfx_mcp_unknown_members", default=_NONE)
_REFUSED: ContextVar[bytes | None] = ContextVar("sfx_mcp_refused_body", default=None)


def unknown_members() -> Mapping[str, Any]:
    """The members of the current call that its tool does not publish."""
    return _UNKNOWN.get()


def refused_body() -> bytes | None:
    """The body of the current call if the strict parser refuses it."""
    return _REFUSED.get()


async def _refused_http_body() -> bytes | None:
    try:
        request = get_http_request()
    except RuntimeError:  # a client in the same process sends values, not text
        return None
    body = await request.body()
    try:
        parse_json_strict(body)
    except CanonicalizationError:
        return body
    return None


class _UnknownMembers(Middleware):
    def __init__(self, parameters: Mapping[str, frozenset[str]]) -> None:
        self._parameters = parameters

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        arguments: dict[str, Any] = context.message.arguments or {}
        published = self._parameters.get(context.message.name)
        unknown = {} if published is None else {k: v for k, v in arguments.items() if k not in published}
        refused = None if published is None else await _refused_http_body()
        if not unknown and refused is None:
            return await call_next(context)
        known = {name: value for name, value in arguments.items() if name not in unknown}
        token, refusal = _UNKNOWN.set(unknown), _REFUSED.set(refused)
        try:
            return await call_next(context.copy(message=context.message.model_copy(update={"arguments": known})))
        finally:
            _REFUSED.reset(refusal)
            _UNKNOWN.reset(token)


def hand_over_unknown_members(server: FastMCP, parameters: Mapping[str, frozenset[str]]) -> None:
    """``parameters`` names the published parameters of every SFX tool."""
    server.add_middleware(_UnknownMembers(parameters))
