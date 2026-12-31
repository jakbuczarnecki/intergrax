# © Artur Czarnecki. All rights reserved.

"""One answer to an unknown member on every door.

FastMCP compares the named arguments with the published parameters before the tool runs and answers
an unknown one in its own words. Here such members are taken out of the call and handed to the SFX
tool: a command tool adds them to the command again, an artifact tool refuses them. The call still
passes every platform gate, and a command is refused by the service layer as it is on the API.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any

import mcp.types as mt
from fastmcp import FastMCP
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import ToolResult

_NONE: Mapping[str, Any] = {}
_UNKNOWN: ContextVar[Mapping[str, Any]] = ContextVar("sfx_mcp_unknown_members", default=_NONE)


def unknown_members() -> Mapping[str, Any]:
    """The members of the current call that its tool does not publish."""
    return _UNKNOWN.get()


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
        if not unknown:
            return await call_next(context)
        known = {name: value for name, value in arguments.items() if name not in unknown}
        token = _UNKNOWN.set(unknown)
        try:
            return await call_next(context.copy(message=context.message.model_copy(update={"arguments": known})))
        finally:
            _UNKNOWN.reset(token)


def hand_over_unknown_members(server: FastMCP, parameters: Mapping[str, frozenset[str]]) -> None:
    """``parameters`` names the published parameters of every SFX tool."""
    server.add_middleware(_UnknownMembers(parameters))
