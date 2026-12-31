# © Artur Czarnecki. All rights reserved.

"""MCP door: the allowlist is the API operation set and nothing wider (SFX-P10-02)."""

from __future__ import annotations

import json

import pytest
from agents.scenario_factory.services.operations import SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from intergrax.contracts.mcp_server_definition import McpHostCustomBinding, resolve_effective_bindings

from scenario_studio_application.mcp.server import (
    build_sfx_mcp_definition,
    build_sfx_mcp_server,
    sfx_mcp_tools,
    tool_name,
)
from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.tests.support import api_client, bearer, harness_auth, principal

pytestmark = pytest.mark.unit

OPERATION_IDS = {item.operation_id for item in SERVICE_CATALOG.operations}


def test_the_allowlist_equals_the_operation_set() -> None:
    definition = build_sfx_mcp_definition(SERVICE_CATALOG)
    exposed = resolve_effective_bindings(definition)
    assert set(definition.exposure_policy.allowed_binding_ids) == OPERATION_IDS
    assert {binding.binding_id for binding in exposed} == OPERATION_IDS
    assert all(isinstance(binding, McpHostCustomBinding) for binding in definition.bindings)


def test_every_tool_is_one_catalog_operation() -> None:
    tools = sfx_mcp_tools(build_service_layer(SfxPorts()), harness_auth(), host_tenant_id="tenant-a")
    assert set(tools) == {tool_name(operation_id) for operation_id in OPERATION_IDS}


async def test_the_composed_server_lists_no_further_tool() -> None:
    fastmcp = pytest.importorskip("fastmcp")
    server = build_sfx_mcp_server(
        layer=build_service_layer(SfxPorts()),
        harness_auth=harness_auth(),
        host_tenant_id="tenant-a",
        host_execution=object(),  # type: ignore[arg-type]
        registry=object(),  # type: ignore[arg-type]
    )
    async with fastmcp.Client(server) as client:
        listed = {tool.name for tool in await client.list_tools()}
    assert listed == {tool_name(operation_id) for operation_id in OPERATION_IDS}


@pytest.mark.parametrize(
    ("operation_id", "content"),
    [
        ("sfx.validate", "{}"),
        ("sfx.open_session", '{"tenant_id": "tenant-b"}'),
        ("sfx.show_job", '{"workspace_id": "w", "scenario_id": "s", "job_id": "j"}'),
    ],
)
async def test_errors_equal_the_api_errors(monkeypatch: pytest.MonkeyPatch, operation_id: str, content: str) -> None:
    pytest.importorskip("fastmcp")
    monkeypatch.setattr(
        "intergrax.applications._shared.mcp_harness_principal.resolve_mcp_caller_principal",
        lambda **_: principal(),
    )
    tools = sfx_mcp_tools(build_service_layer(SfxPorts()), harness_auth(), host_tenant_id="tenant-a")
    tool = tools[tool_name(operation_id)]

    # A command tool takes the members of its command; an artifact tool takes the document.
    over_mcp = await (tool(content=content) if operation_id == "sfx.validate" else tool(**json.loads(content)))
    over_api = api_client().post(route_path(operation_id), content=content, headers=bearer()).json()

    assert json.dumps(over_mcp, sort_keys=True) == json.dumps(over_api, sort_keys=True)
