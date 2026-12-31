# © Artur Czarnecki. All rights reserved.

"""The input and output schemas an MCP client reads, generated from the Tier-2 contracts (PC-1).

They are the schemas of the OpenAPI document. FastMCP would derive an input schema from the tool
signature, which cannot say what a caller must send, and only ``object`` for a result. Publishing
adds no check: the service layer alone validates a call.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache
from typing import Any

import mcp.types as mt
from agents.scenario_factory.services.operations import COMMAND_TYPES, DERIVED_INPUTS
from agents.scenario_factory.services.results import RESULT_TYPES
from fastmcp import FastMCP
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import Tool
from pydantic import BaseModel
from pydantic.json_schema import models_json_schema

from scenario_studio_application.serving.door import SfxErrorBody
from scenario_studio_application.serving.openapi_export import optional_members, result_envelope

_REF = "#/$defs/{model}"
_TEXT_OR_NULL = {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}
#: The request context, which the API takes from headers.
CONTEXT_PARAMETERS: Mapping[str, dict[str, Any]] = {
    "mode": {"type": "string", "default": "MANUAL"},
    "level": _TEXT_OR_NULL,
    "workspace": _TEXT_OR_NULL,
}


def _generated(models: Sequence[type[BaseModel]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    mapping, document = models_json_schema([(model, "validation") for model in models], ref_template=_REF)
    return [mapping[(model, "validation")] for model in models], document.get("$defs", {})


def _with_definitions(schema: dict[str, Any], definitions: dict[str, Any]) -> dict[str, Any]:
    return {**schema, "$defs": definitions} if definitions else schema


@cache
def input_schema(operation_id: str) -> dict[str, Any]:
    command = COMMAND_TYPES.get(operation_id)
    if command is None:
        content = {"type": "string", "description": "The operation input, a JSON object written as text."}
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {"content": content, **CONTEXT_PARAMETERS},
            "required": ["content"],
        }
    (reference,), definitions = _generated([command])
    name = reference["$ref"].rsplit("/", 1)[1]
    schema = dict(definitions[name])
    if operation_id in DERIVED_INPUTS:
        schema = optional_members(schema, definitions, DERIVED_INPUTS[operation_id])
    schema["properties"] = {**schema["properties"], **CONTEXT_PARAMETERS}
    return _with_definitions(schema, _reachable(schema, definitions))


@cache
def output_schema(operation_id: str) -> dict[str, Any]:
    """The result or ``sfx.error``; MCP asks for an object at the root."""
    (*records, refusal), definitions = _generated([*RESULT_TYPES[operation_id], SfxErrorBody])
    schema = {"type": "object", "anyOf": [result_envelope(operation_id, records), refusal]}
    return _with_definitions(schema, definitions)


def _reachable(schema: Any, definitions: dict[str, Any]) -> dict[str, Any]:
    """The definitions ``schema`` still refers to, directly or not."""
    found: dict[str, Any] = {}
    waiting = [schema]
    while waiting:
        node = waiting.pop()
        if isinstance(node, dict):
            name = str(node.get("$ref", "")).rpartition("/")[2]
            if name in definitions and name not in found:
                found[name] = definitions[name]
                waiting.append(definitions[name])
            waiting.extend(node.values())
        elif isinstance(node, list):
            waiting.extend(node)
    return {name: found[name] for name in sorted(found)}


class _PublishedSchemas(Middleware):
    def __init__(self, operations: Mapping[str, str]) -> None:
        self._operations = operations

    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        return [self._published(tool) for tool in await call_next(context)]

    def _published(self, tool: Tool) -> Tool:
        operation_id = self._operations.get(tool.name)
        if operation_id is None:
            return tool
        schemas = {"parameters": input_schema(operation_id), "output_schema": output_schema(operation_id)}
        return tool.model_copy(update=schemas)


def publish_schemas(server: FastMCP, operations: Mapping[str, str]) -> None:
    """``operations`` names the SFX operation behind every tool."""
    server.add_middleware(_PublishedSchemas(operations))
