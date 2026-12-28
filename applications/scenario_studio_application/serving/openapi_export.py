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
from agents.scenario_factory.services.operations import COMMAND_TYPES, SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from fastapi import FastAPI
from intergrax.http_auth.harness_auth import HarnessAuthState
from pydantic.json_schema import models_json_schema

from scenario_studio_application.serving.api_v1 import register_sfx_routes, route_path

SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "openapi.json"
_REF = "#/components/schemas/{model}"


def openapi_document() -> dict[str, Any]:
    app = FastAPI(title="Scenario Studio SFX API", version=SFX_API_VERSION)
    register_sfx_routes(app, build_service_layer(SfxPorts()), HarnessAuthState(), host_tenant_id="openapi-export")
    document = app.openapi()
    contracts = [contract for _, contract in sorted(CONTRACTS_BY_SCHEMA_ID.items())]
    mapping, definitions = models_json_schema(
        [(model, "validation") for model in (*COMMAND_TYPES.values(), *contracts)], ref_template=_REF
    )
    components = document.setdefault("components", {})
    components.setdefault("schemas", {}).update(definitions.get("$defs", {}))
    components["securitySchemes"] = {
        "bearer": {"type": "http", "scheme": "bearer", "bearerFormat": "JWT"},
        "apiKey": {"type": "apiKey", "in": "header", "name": "X-Api-Key"},
    }
    document["security"] = [{"bearer": []}, {"apiKey": []}]
    for operation_id, command in COMMAND_TYPES.items():
        body = document["paths"][route_path(operation_id)]["post"]["requestBody"]
        body["content"]["application/json"]["schema"] = mapping[(command, "validation")]
    # An artifact operation takes any canonical contract; the service layer selects it by schema_version.
    artifacts = {"type": "object", "anyOf": [mapping[(contract, "validation")] for contract in contracts]}
    for operation in SERVICE_CATALOG.operations:
        if operation.operation_id not in COMMAND_TYPES:
            body = document["paths"][route_path(operation.operation_id)]["post"]["requestBody"]
            body["content"]["application/json"]["schema"] = artifacts
    return document


def render_openapi() -> str:
    return json.dumps(openapi_document(), indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def main() -> None:
    SNAPSHOT_PATH.write_text(render_openapi(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
