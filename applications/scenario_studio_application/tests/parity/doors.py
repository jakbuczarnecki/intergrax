# © Artur Czarnecki. All rights reserved.

"""One call of one operation through each door, answered in one comparable shape.

API and MCP run their real transport over the given service layer; the caller is a test
principal injected where each door resolves it. The CLI runs ``main`` on a local file.
"""

from __future__ import annotations

import asyncio
import importlib
import io
import json
from collections.abc import Awaitable
from contextlib import redirect_stderr, redirect_stdout
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.cli.main import COMMANDS, main
from agents.scenario_factory.services import SfxServiceLayer
from agents.scenario_factory.services.operations import COMMAND_TYPES
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.http_auth.harness_principal import HarnessAuthenticatedPrincipal
from jsonschema import Draft202012Validator

from scenario_studio_application.mcp.server import sfx_mcp_tools, tool_name
from scenario_studio_application.serving.api_v1 import register_sfx_routes, route_path
from scenario_studio_application.tests.support import harness_auth

MCP_NOT_RUN = "NOT RUN: MCP door, fastmcp is not installed (extra 'mcp')"
_API_AUTHENTICATE = "scenario_studio_application.serving.api_v1.authenticate"
_MCP_PRINCIPAL = "intergrax.applications._shared.mcp_harness_principal.resolve_mcp_caller_principal"


def require_fastmcp() -> Any:
    """A missing package fails the comparison: a skipped door would leave parity unproven behind a green run."""
    try:
        return importlib.import_module("fastmcp")
    except ImportError:
        pytest.fail(MCP_NOT_RUN)


async def _awaited(call: Awaitable[dict[str, object]]) -> dict[str, object]:
    return await call


def cli_command(operation_id: str) -> str | None:
    return next((name for name, target in COMMANDS.items() if target == operation_id), None)


def via_api(
    layer: SfxServiceLayer,
    operation_id: str,
    content: bytes,
    caller: HarnessAuthenticatedPrincipal | None,
    *,
    level: str | None = None,
    mode: str = "MANUAL",
    workspace: str | None = None,
) -> dict[str, Any]:
    app = FastAPI()
    register_sfx_routes(app, layer, harness_auth(), host_tenant_id=_host_tenant(caller))
    options = {"mode": mode, "level": level, "workspace": workspace}
    params = {name: value for name, value in options.items() if value is not None}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_API_AUTHENTICATE, lambda *_, **__: caller)
        response = TestClient(app).post(route_path(operation_id), content=content, params=params)
    return response.json()


def _host_tenant(caller: HarnessAuthenticatedPrincipal | None) -> str:
    """The doors serve the caller's own tenant here, so the record scoping behind them is compared."""
    return caller.tenant_id if caller is not None and caller.tenant_id else "tenant-a"


def via_mcp(
    layer: SfxServiceLayer,
    operation_id: str,
    content: bytes,
    caller: HarnessAuthenticatedPrincipal | None,
    *,
    level: str | None = None,
    mode: str = "MANUAL",
    workspace: str | None = None,
    recorded: bool = False,
) -> dict[str, Any]:
    """An artifact tool takes ``content``; a command tool takes one argument per member.

    ``recorded`` marks a layer that answers a stand-in instead of a result of the operation.
    """
    require_fastmcp()
    tools = sfx_mcp_tools(layer, harness_auth(), host_tenant_id=_host_tenant(caller))
    tool = tools[tool_name(operation_id)]
    arguments = json.loads(content) if operation_id in COMMAND_TYPES else {"content": content.decode("utf-8")}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_MCP_PRINCIPAL, lambda **_: caller)
        body = asyncio.run(_awaited(tool(**arguments, mode=mode, level=level, workspace=workspace)))
    if not recorded:
        _validator(operation_id).validate(body)
    return body


@cache
def _validator(operation_id: str) -> Draft202012Validator:
    """An MCP client checks every answer against the published output schema."""
    from scenario_studio_application.mcp.published_schemas import output_schema

    return Draft202012Validator(output_schema(operation_id))


def _unique_members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len({name for name, _ in pairs}) != len(pairs):
        raise ValueError("duplicate member")
    return dict(pairs)


def mcp_can_send(operation_id: str, content: bytes) -> bool:
    """Whether named arguments can hold the input: an object without repeated members.

    Repeated names reach a command tool only as raw HTTP text (``tests/host/test_mcp_raw_calls.py``).
    """
    if operation_id not in COMMAND_TYPES:
        return True
    try:
        data = json.loads(content, object_pairs_hook=_unique_members)
    except ValueError:
        return False
    return isinstance(data, dict)


def via_cli(operation_id: str, content: bytes, directory: Path, *options: str) -> dict[str, Any]:
    """The CLI builds its own service layer; its output is mapped to the API body shape."""
    command = cli_command(operation_id)
    assert command is not None, f"{operation_id} is not a CLI command"
    path = directory / "input.json"
    path.write_bytes(content)
    out, err = (io.TextIOWrapper(io.BytesIO(), encoding="utf-8") for _ in range(2))
    with redirect_stdout(out), redirect_stderr(err):
        exit_code = main([command, str(path), *options])
    out.flush()
    err.flush()
    if exit_code != 0:
        return json.loads(err.buffer.getvalue())  # type: ignore[attr-defined]
    data: bytes = out.buffer.getvalue()  # type: ignore[attr-defined]
    if command == "canonicalize":
        return {"canonical_json": data.decode("utf-8")}
    body = json.loads(data)
    body.pop("valid", None)
    return body


DOORS = {"STUDIO": via_api, "MCP": via_mcp}


def comparable(body: dict[str, Any], like: dict[str, Any]) -> dict[str, Any]:
    """``body`` reduced to the members the CLI renders in ``like``."""
    return {name: body[name] for name in like}
