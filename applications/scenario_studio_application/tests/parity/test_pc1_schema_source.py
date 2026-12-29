# © Artur Czarnecki. All rights reserved.

"""PC-1: door schemas come from the Tier-2 contracts; snapshot drift is ``serving/test_openapi``."""

from __future__ import annotations

import inspect
import json

import pytest
from agents.scenario_factory.services.operations import COMMAND_TYPES, SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts

from scenario_studio_application.mcp.server import sfx_mcp_tools, tool_name
from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.serving.openapi_export import SNAPSHOT_PATH
from scenario_studio_application.tests.support import harness_auth

pytestmark = pytest.mark.unit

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
