# © Artur Czarnecki. All rights reserved.

"""MCP tools generated from the catalog: exactly the SFX operations, nothing else.

FastMCP is imported only when the server is composed.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Final, cast

from agents.scenario_factory.services import SFX_API_VERSION, OperationCatalog, SfxError, SfxServiceLayer
from agents.scenario_factory.services.operations import COMMAND_TYPES
from intergrax.contracts.mcp_server_definition import (
    McpExposurePolicy,
    McpHostCustomBinding,
    McpServerDefinition,
)
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from pydantic import BaseModel
from pydantic.experimental.missing_sentinel import MISSING
from pydantic.functional_validators import SkipValidation

from scenario_studio_application.serving.door import error_body, invoke, request_context, require_host_tenant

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
        display_name=f"Scenario Studio MCP (SFX API {SFX_API_VERSION})",
        default_capability="echo.basic",
        bindings=bindings,
        exposure_policy=McpExposurePolicy(
            enabled=True, allowed_binding_ids=tuple(item.operation_id for item in catalog.operations)
        ),
    )


async def _invoke(
    layer: SfxServiceLayer,
    operation_id: str,
    harness_auth: HarnessAuthState,
    content: bytes | None,
    *,
    host_tenant_id: str,
    mode: str,
    level: str | None,
    workspace: str | None,
) -> dict[str, object]:
    from intergrax.applications._shared.mcp_harness_principal import resolve_mcp_caller_principal
    from intergrax.applications._shared.mcp_identity_mode import McpIdentityMode

    from scenario_studio_application.mcp.unknown_members import refused_body

    principal = resolve_mcp_caller_principal(harness_auth=harness_auth, identity_mode=McpIdentityMode.HARNESS_BOUND)
    try:
        context = request_context(
            principal, door="MCP", host_tenant_id=host_tenant_id, mode=mode, level=level, workspace=workspace
        )
        refused = refused_body()
        if refused is not None:
            return await asyncio.to_thread(invoke, layer, operation_id, refused, context)
        if content is None:
            raise SfxError(
                "sfx.validation.failed",
                "an artifact tool takes the operation input as text in the one argument content",
                pointer="/content",
            )
        return await asyncio.to_thread(invoke, layer, operation_id, content, context)
    except SfxError as error:
        return error_body(error)


#: What a call that names no request context means, as on the API.
_CONTEXT_DEFAULTS: Final[dict[str, object]] = {"mode": "MANUAL", "level": None, "workspace": None}


def _artifact_tool(
    layer: SfxServiceLayer, operation_id: str, harness_auth: HarnessAuthState, host_tenant_id: str
) -> McpTool:
    """One tool for a whole artifact: ``content`` reaches the strict parser of the service layer as sent."""

    async def call(**arguments: Any) -> dict[str, object]:
        from scenario_studio_application.mcp.unknown_members import unknown_members

        arguments = {**_CONTEXT_DEFAULTS, **arguments}
        content = arguments.get("content", MISSING)
        return await _invoke(
            layer,
            operation_id,
            harness_auth,
            # A lone surrogate is refused by the parser.
            content.encode("utf-8", "surrogatepass") if isinstance(content, str) and not unknown_members() else None,
            host_tenant_id=host_tenant_id,
            mode=arguments["mode"],
            level=arguments["level"],
            workspace=arguments["workspace"],
        )

    doc = f"{operation_id}: content is the operation input as a JSON object."
    return _described(
        call, operation_id, doc, [_parameter("content", _published(str), MISSING), *_context_parameters()]
    )


def _parameter(name: str, annotation: Any, default: object) -> inspect.Parameter:
    return inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default, annotation=annotation)


def _context_parameters() -> list[inspect.Parameter]:
    """The request context is checked by ``request_context``, as the API parameters are."""
    types = {"mode": str, "level": str | None, "workspace": str | None}
    return [_parameter(name, _published(types[name]), default) for name, default in _CONTEXT_DEFAULTS.items()]


def _described(call: McpTool, operation_id: str, doc: str, parameters: list[inspect.Parameter]) -> McpTool:
    call.__name__ = tool_name(operation_id)
    call.__doc__ = doc
    call.__signature__ = inspect.Signature(parameters, return_annotation=dict[str, object])  # type: ignore[attr-defined]
    call.__annotations__ = {item.name: item.annotation for item in parameters} | {"return": dict[str, object]}
    return call


def _published(annotation: Any) -> Any:
    """``SkipValidation[annotation]`` for an annotation known only at run time."""
    return cast(Any, SkipValidation).__class_getitem__(annotation)


def _command_tool(
    layer: SfxServiceLayer,
    operation_id: str,
    harness_auth: HarnessAuthState,
    host_tenant_id: str,
    command: type[BaseModel],
) -> McpTool:
    """One tool parameter per command member.

    The published schema is the member's; nothing is validated or defaulted here, so the service
    layer parses and refuses exactly as on the API. An omitted member stays omitted.
    """

    async def call(**arguments: Any) -> dict[str, object]:
        from scenario_studio_application.mcp.unknown_members import unknown_members

        given = {**_CONTEXT_DEFAULTS, **arguments}
        supplied = {name: value for name, value in given.items() if value is not MISSING}
        mode, level, workspace = supplied.pop("mode"), supplied.pop("level"), supplied.pop("workspace")
        # A lone surrogate reaches the strict parser and is refused there.
        content = json.dumps({**supplied, **unknown_members()}, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8", "surrogatepass"
        )
        return await _invoke(
            layer,
            operation_id,
            harness_auth,
            content,
            host_tenant_id=host_tenant_id,
            mode=mode,
            level=level,
            workspace=workspace,
        )

    parameters = [
        _parameter(name, _published(field.rebuild_annotation()), MISSING)
        for name, field in command.model_fields.items()
    ]
    required = ", ".join(name for name, field in command.model_fields.items() if field.is_required())
    doc = f"{operation_id} ({command.__name__}). Required members: {required}."
    return _described(call, operation_id, doc, [*parameters, *_context_parameters()])


def sfx_mcp_tools(layer: SfxServiceLayer, harness_auth: HarnessAuthState, *, host_tenant_id: str) -> dict[str, McpTool]:
    require_host_tenant(host_tenant_id)
    tools: dict[str, McpTool] = {}
    for item in layer.catalog.operations:
        command = COMMAND_TYPES.get(item.operation_id)
        tools[tool_name(item.operation_id)] = (
            _artifact_tool(layer, item.operation_id, harness_auth, host_tenant_id)
            if command is None
            else _command_tool(layer, item.operation_id, harness_auth, host_tenant_id, command)
        )
    return tools


def build_sfx_mcp_server(
    *,
    layer: SfxServiceLayer,
    harness_auth: HarnessAuthState,
    host_tenant_id: str,
    host_execution: HostTaskExecutionPort,
    registry: AgentRegistryRead,
) -> FastMCP:
    from intergrax.applications._shared.mcp_host_mount import compose_mcp_fastmcp_for_definition
    from intergrax.applications._shared.mcp_identity_mode import McpIdentityMode
    from intergrax.applications._shared.mcp_server_engine import McpServerCompositionDeps

    from scenario_studio_application.mcp.published_schemas import publish_schemas
    from scenario_studio_application.mcp.unknown_members import hand_over_unknown_members

    tools = sfx_mcp_tools(layer, harness_auth, host_tenant_id=host_tenant_id)
    server = compose_mcp_fastmcp_for_definition(
        build_sfx_mcp_definition(layer.catalog),
        McpServerCompositionDeps(
            host_execution=host_execution,
            registry=registry,
            custom_host_tools=tools,
            identity_mode=McpIdentityMode.HARNESS_BOUND,
            fails_closed=True,
            harness_auth=harness_auth,
        ),
    )
    hand_over_unknown_members(
        server, {name: frozenset(inspect.signature(tool).parameters) for name, tool in tools.items()}
    )
    publish_schemas(server, {tool_name(item.operation_id): item.operation_id for item in layer.catalog.operations})
    return server
