# © Artur Czarnecki. All rights reserved.

"""Deterministic OpenAPI document of the SFX routes.

``python -m scenario_studio_application.serving.openapi_export`` rewrites the committed snapshot.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agents.scenario_factory.contracts import CONTRACTS_BY_SCHEMA_ID
from agents.scenario_factory.services import SFX_API_VERSION
from agents.scenario_factory.services.derived import DERIVED_MEMBERS
from agents.scenario_factory.services.operations import (
    COMMAND_TYPES,
    DERIVED_INPUTS,
    SERVICE_CATALOG,
    build_service_layer,
)
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.services.results import CANONICAL_JSON_OPERATIONS, RESULT_TYPES
from fastapi import FastAPI
from intergrax.http_auth.harness_auth import HarnessAuthState
from pydantic.json_schema import models_json_schema

from scenario_studio_application.serving.api_v1 import register_sfx_routes, route_path
from scenario_studio_application.serving.door import ERROR_STATUSES, SfxErrorBody

SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "openapi.json"
_REF = "#/components/schemas/{model}"


def openapi_document() -> dict[str, Any]:
    app = FastAPI(title="Scenario Studio SFX API", version=SFX_API_VERSION)
    register_sfx_routes(app, build_service_layer(SfxPorts()), HarnessAuthState(), host_tenant_id="openapi-export")
    document = app.openapi()
    contracts = [contract for _, contract in sorted(CONTRACTS_BY_SCHEMA_ID.items())]
    results = [model for models in RESULT_TYPES.values() for model in models]
    models = dict.fromkeys((*COMMAND_TYPES.values(), *contracts, *results, SfxErrorBody))
    mapping, definitions = models_json_schema([(model, "validation") for model in models], ref_template=_REF)
    components = document.setdefault("components", {})
    components.setdefault("schemas", {}).update(definitions.get("$defs", {}))
    components["securitySchemes"] = {
        "bearer": {"type": "http", "scheme": "bearer", "bearerFormat": "JWT"},
        "apiKey": {"type": "apiKey", "in": "header", "name": "X-Api-Key"},
    }
    document["security"] = [{"bearer": []}, {"apiKey": []}]
    for operation_id, command in COMMAND_TYPES.items():
        body = document["paths"][route_path(operation_id)]["post"]["requestBody"]
        schema = mapping[(command, "validation")]
        if operation_id in DERIVED_INPUTS:
            schema = optional_members(schema, components["schemas"], DERIVED_INPUTS[operation_id])
        body["content"]["application/json"]["schema"] = schema
    # An artifact operation takes any canonical contract; the service layer selects it by schema_version.
    artifacts = {"type": "object", "anyOf": [mapping[(contract, "validation")] for contract in contracts]}
    for operation in SERVICE_CATALOG.operations:
        if operation.operation_id not in COMMAND_TYPES:
            body = document["paths"][route_path(operation.operation_id)]["post"]["requestBody"]
            body["content"]["application/json"]["schema"] = artifacts
    refusal = {"application/json": {"schema": mapping[(SfxErrorBody, "validation")]}}
    for operation in SERVICE_CATALOG.operations:
        operation_id = operation.operation_id
        records = [mapping[(model, "validation")] for model in RESULT_TYPES[operation_id]]
        responses = {
            str(status): {"description": "The operation was refused", "content": refusal} for status in ERROR_STATUSES
        }
        responses["200"] = {
            "description": "The operation succeeded",
            "content": {"application/json": {"schema": result_envelope(operation_id, records)}},
        }
        document["paths"][route_path(operation_id)]["post"]["responses"] = responses
    # The validation error of the framework is answered by no route; drop what nothing references.
    for name in ("HTTPValidationError", "ValidationError"):
        components["schemas"].pop(name, None)
    return document


def optional_members(schema: dict[str, Any], components: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    """An inline copy of ``schema`` in which the record at ``path`` does not require derived members."""
    resolved = dict(components[schema["$ref"].rsplit("/", 1)[1]]) if "$ref" in schema else dict(schema)
    if path:
        properties = dict(resolved["properties"])
        properties[path[0]] = optional_members(properties[path[0]], components, path[1:])
        resolved["properties"] = properties
    else:
        resolved["required"] = [name for name in resolved["required"] if name not in DERIVED_MEMBERS]
    return resolved


def result_envelope(operation_id: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    """The wire body of ``door.result_body`` around the operation's declared result."""
    record: dict[str, Any] = {"type": "null"}
    if records:
        record = records[0] if len(records) == 1 else {"anyOf": records}
    properties: dict[str, Any] = {
        "operation_id": {"type": "string", "const": operation_id},
        "schema_id": {"type": "string"},
        "canonical_digest": {"type": "string"},
        "record": record,
    }
    if operation_id in CANONICAL_JSON_OPERATIONS:
        properties["canonical_json"] = {"type": "string"}
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": list(properties),
    }


def render_openapi() -> str:
    return json.dumps(openapi_document(), indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def main() -> None:
    SNAPSHOT_PATH.write_text(render_openapi(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
