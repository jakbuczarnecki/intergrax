# © Artur Czarnecki. All rights reserved.

"""PC-1: door schemas come from the Tier-2 contracts; snapshot drift is ``serving/test_openapi``."""

from __future__ import annotations

import inspect
import json
import re
from typing import Any

import pytest
from agents.scenario_factory.services.operations import COMMAND_TYPES, SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from intergrax.contracts.mcp_server_definition import compute_mcp_exposure_schema_fingerprint

from scenario_studio_application.mcp.server import (
    build_sfx_mcp_definition,
    build_sfx_mcp_server,
    sfx_mcp_tools,
    tool_name,
)
from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.serving.openapi_export import SNAPSHOT_PATH
from scenario_studio_application.tests.parity.doors import require_fastmcp
from scenario_studio_application.tests.support import harness_auth

pytestmark = pytest.mark.unit

_CONTEXT = {"mode", "level", "workspace"}
#: The exposed MCP tool set. A change here is a change of the API version's operation map (PC-6).
_EXPOSURE_FINGERPRINT = "sha256:a469b2630f519cb6d37432d24a84d8da9398b0f959b0da03d291aefbd2859c4d"
_ARTIFACT_OPERATIONS = sorted({item.operation_id for item in SERVICE_CATALOG.operations} - set(COMMAND_TYPES))


def _snapshot() -> dict:  # type: ignore[type-arg]
    return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))


def _body_schema(operation_id: str) -> dict:  # type: ignore[type-arg]
    post = _snapshot()["paths"][route_path(operation_id)]["post"]
    return post["requestBody"]["content"]["application/json"]["schema"]


@pytest.mark.parametrize("operation_id", sorted(COMMAND_TYPES))
def test_the_committed_document_types_a_command_body_from_its_model(operation_id: str) -> None:
    command = COMMAND_TYPES[operation_id]
    body = _body_schema(operation_id)
    # A record whose derived members may be omitted is written out in place instead of referenced.
    component = _snapshot()["components"]["schemas"][body["$ref"].rsplit("/", 1)[1]] if "$ref" in body else body

    assert set(component["properties"]) == set(command.model_json_schema()["properties"])
    assert component["additionalProperties"] is False


@pytest.mark.parametrize("operation_id", _ARTIFACT_OPERATIONS)
def test_an_artifact_body_is_typed_by_the_contracts(operation_id: str) -> None:
    references = [item["$ref"] for item in _body_schema(operation_id)["anyOf"]]

    assert references
    assert all(reference.rsplit("/", 1)[1] in _snapshot()["components"]["schemas"] for reference in references)


@pytest.mark.parametrize("operation_id", sorted(COMMAND_TYPES))
def test_an_mcp_tool_schema_names_the_command_members(operation_id: str) -> None:
    tool = sfx_mcp_tools(build_service_layer(SfxPorts()), harness_auth(), host_tenant_id="tenant-a")[
        tool_name(operation_id)
    ]

    parameters = set(inspect.signature(tool).parameters)
    assert parameters == set(COMMAND_TYPES[operation_id].model_fields) | {"mode", "level", "workspace"}


def _referenced(schema: Any) -> Any:
    """``schema`` with every component reference written the way an MCP schema writes it."""
    return json.loads(json.dumps(schema).replace("#/components/schemas/", "#/$defs/"))


def _definitions(schema: Any) -> dict[str, Any]:
    components = _referenced(_snapshot()["components"]["schemas"])
    found: dict[str, Any] = {}
    waiting = [schema]
    while waiting:
        for name in re.findall(r'"#/\$defs/([^"]+)"', json.dumps(waiting.pop())):
            if name not in found:
                found[name] = components[name]
                waiting.append(components[name])
    return found


@pytest.mark.parametrize("operation_id", [item.operation_id for item in SERVICE_CATALOG.operations])
def test_an_mcp_output_schema_is_the_one_of_the_committed_document(operation_id: str) -> None:
    require_fastmcp()
    from scenario_studio_application.mcp.published_schemas import output_schema

    responses = _snapshot()["paths"][route_path(operation_id)]["post"]["responses"]
    result, refusal = (
        _referenced(responses[status]["content"]["application/json"]["schema"]) for status in ("200", "422")
    )
    published = output_schema(operation_id)

    assert published["type"] == "object"
    assert published["anyOf"] == [result, refusal]
    assert published["$defs"] == _definitions(published["anyOf"])


@pytest.mark.parametrize("operation_id", sorted(COMMAND_TYPES))
def test_an_mcp_input_schema_is_the_one_of_the_committed_document(operation_id: str) -> None:
    require_fastmcp()
    from scenario_studio_application.mcp.published_schemas import input_schema

    body = _referenced(_body_schema(operation_id))
    if "$ref" in body:
        body = _referenced(_snapshot()["components"]["schemas"][body["$ref"].rsplit("/", 1)[1]])
    published = dict(input_schema(operation_id))
    definitions = published.pop("$defs", {})
    members = {name: value for name, value in published["properties"].items() if name not in _CONTEXT}

    assert set(published["properties"]) - set(members) == _CONTEXT
    assert {**published, "properties": members} == body
    assert definitions == _definitions(body)


async def test_an_mcp_client_reads_the_generated_schemas() -> None:
    fastmcp = require_fastmcp()
    from fastmcp.utilities.json_schema import dereference_refs

    from scenario_studio_application.mcp.published_schemas import input_schema, output_schema

    server = build_sfx_mcp_server(
        layer=build_service_layer(SfxPorts()),
        harness_auth=harness_auth(),
        host_tenant_id="tenant-a",
        host_execution=object(),  # type: ignore[arg-type]
        registry=object(),  # type: ignore[arg-type]
    )
    async with fastmcp.Client(server) as client:
        listed = {tool.name: tool for tool in await client.list_tools()}

    assert set(listed) == {tool_name(item.operation_id) for item in SERVICE_CATALOG.operations}
    for item in SERVICE_CATALOG.operations:
        tool = listed[tool_name(item.operation_id)]
        assert tool.inputSchema == dereference_refs(input_schema(item.operation_id)), item.operation_id
        assert tool.outputSchema == dereference_refs(output_schema(item.operation_id)), item.operation_id


def test_the_mcp_exposure_is_pinned() -> None:
    fingerprint = compute_mcp_exposure_schema_fingerprint(build_sfx_mcp_definition(SERVICE_CATALOG))

    assert fingerprint == _EXPOSURE_FINGERPRINT
