# © Artur Czarnecki. All rights reserved.

"""MCP tools generated from the catalog: exactly the SFX operations, nothing else.

FastMCP is imported only when the server is composed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from agents.scenario_factory.services import OperationCatalog, SfxError, SfxServiceLayer
from intergrax.contracts.mcp_server_definition import (
    McpExposurePolicy,
    McpHostCustomBinding,
    McpServerDefinition,
)
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead

from scenario_studio_application.serving.door import error_body, invoke, request_context

if TYPE_CHECKING:
    from fastmcp import FastMCP

McpTool = Callable[..., Awaitable[dict[str, object]]]


def tool_name(operation_id: str) -> str:
    return operation_id.replace(".", "_")


def build_sfx_mcp_definition(catalog: OperationCatalog) -> McpServerDefinition:
    """The allowlist is the catalog itself; no builtin or catalog-tool binding exists."""
    bindings = tuple(
        McpHostCustomBinding(binding_id=item.operation_id, tool_name=tool_name(item.operation_id))
        for item in catalog.operations
    )
    return McpServerDefinition(
        server_id="scenario_studio.sfx",
        display_name="Scenario Studio MCP",
        default_capability="echo.basic",
        bindings=bindings,
        exposure_policy=McpExposurePolicy(
            enabled=True, allowed_binding_ids=tuple(item.operation_id for item in catalog.operations)
        ),
    )


def _tool(layer: SfxServiceLayer, operation_id: str, harness_auth: HarnessAuthState) -> McpTool:
    async def call(
        content: str, mode: str = "MANUAL", level: str | None = None, workspace: str | None = None
    ) -> dict[str, object]:
        from intergrax.applications._shared.mcp_harness_principal import resolve_mcp_caller_principal
        from intergrax.applications._shared.mcp_identity_mode import McpIdentityMode

        principal = resolve_mcp_caller_principal(harness_auth=harness_auth, identity_mode=McpIdentityMode.HARNESS_BOUND)
        try:
            context = request_context(principal, door="MCP", mode=mode, level=level, workspace=workspace)
            return await asyncio.to_thread(invoke, layer, operation_id, content.encode("utf-8"), context)
        except SfxError as error:
            return error_body(error)

    call.__name__ = tool_name(operation_id)
    call.__doc__ = f"{operation_id}: content is the operation input as a JSON object."
    return call


def sfx_mcp_tools(layer: SfxServiceLayer, harness_auth: HarnessAuthState) -> dict[str, McpTool]:
    return {
        tool_name(item.operation_id): _tool(layer, item.operation_id, harness_auth) for item in layer.catalog.operations
    }


def build_sfx_mcp_server(
    *,
    layer: SfxServiceLayer,
    harness_auth: HarnessAuthState,
    host_execution: HostTaskExecutionPort,
    registry: AgentRegistryRead,
) -> FastMCP:
    from intergrax.applications._shared.mcp_host_mount import compose_mcp_fastmcp_for_definition
    from intergrax.applications._shared.mcp_identity_mode import McpIdentityMode
    from intergrax.applications._shared.mcp_server_engine import McpServerCompositionDeps

    return compose_mcp_fastmcp_for_definition(
        build_sfx_mcp_definition(layer.catalog),
        McpServerCompositionDeps(
            host_execution=host_execution,
            registry=registry,
            custom_host_tools=sfx_mcp_tools(layer, harness_auth),
            identity_mode=McpIdentityMode.HARNESS_BOUND,
            fails_closed=True,
            harness_auth=harness_auth,
        ),
    )
