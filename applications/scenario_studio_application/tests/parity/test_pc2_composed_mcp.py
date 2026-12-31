# © Artur Czarnecki. All rights reserved.

"""PC-2 and PC-4 on the composed MCP server, where platform gates wrap every SFX tool.

The bytes go through a real MCP client, so the argument checks of the server library count too.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

import pytest
from agents.scenario_factory.services import MAX_INPUT_BYTES, SfxServiceLayer
from agents.scenario_factory.services.operations import COMMAND_TYPES, SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.parity.samples import WORKSPACE, encode, sample

from scenario_studio_application.mcp.server import build_sfx_mcp_server, tool_name
from scenario_studio_application.tests.parity.doors import mcp_can_send, require_fastmcp, via_api
from scenario_studio_application.tests.parity.test_pc2_errors import CORPUS
from scenario_studio_application.tests.support import harness_auth, members, principal

pytestmark = pytest.mark.unit

_PRINCIPAL = "intergrax.applications._shared.mcp_harness_principal.resolve_mcp_caller_principal"
_GATE = "intergrax.applications._shared.mcp_server_engine.require_mcp_caller_principal"


async def _call_all(layer: SfxServiceLayer, calls: Sequence[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    fastmcp = require_fastmcp()
    server = build_sfx_mcp_server(
        layer=layer,
        harness_auth=harness_auth(),
        host_tenant_id="tenant-a",
        host_execution=object(),  # type: ignore[arg-type]
        registry=object(),  # type: ignore[arg-type]
    )
    bodies: list[dict[str, Any]] = []
    async with fastmcp.Client(server) as client:
        for operation_id, arguments in calls:
            result = await client.call_tool(tool_name(operation_id), arguments, raise_on_error=False)
            text = result.content[0].text
            bodies.append({"wire_error": text} if result.is_error else json.loads(text))
    return bodies


async def _call(operation_id: str, content: bytes) -> dict[str, Any]:
    return (await _call_all(build_service_layer(SfxPorts()), [(operation_id, {"content": content.decode()})]))[0]


def _arguments(operation_id: str, content: bytes) -> dict[str, Any]:
    arguments = json.loads(content) if operation_id in COMMAND_TYPES else {"content": content.decode()}
    return {**arguments, "workspace": WORKSPACE}


@pytest.mark.parametrize("rule", sorted(CORPUS))
async def test_every_operation_refuses_an_invalid_input_as_the_api_does(
    rule: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_fastmcp()
    monkeypatch.setattr(_PRINCIPAL, lambda **_: principal())
    monkeypatch.setattr(_GATE, lambda **_: principal())
    layer = build_service_layer(SfxPorts(memberships=members()))
    build = CORPUS[rule][0]
    operations = [
        item.operation_id
        for item in SERVICE_CATALOG.operations
        # A command tool takes members, so it cannot be sent 5 MiB of blanks: the next test sends one long member.
        # An MCP client writes NaN and Infinity as null: ``tests/host/test_mcp_raw_calls.py`` sends the raw text.
        if not (rule in ("too_large", "not_a_number", "beyond_a_double") and item.operation_id in COMMAND_TYPES)
        and mcp_can_send(item.operation_id, build(sample(item.operation_id, "MCP")))
    ]

    over_mcp = await _call_all(layer, [(name, _arguments(name, build(sample(name, "MCP")))) for name in operations])

    assert operations
    for name, body in zip(operations, over_mcp, strict=True):
        over_api = await asyncio.to_thread(
            via_api, layer, name, build(sample(name, "STUDIO")), principal(), workspace=WORKSPACE
        )
        assert body == over_api, name


async def test_a_command_above_the_size_bound_is_refused_as_the_api_does(monkeypatch: pytest.MonkeyPatch) -> None:
    require_fastmcp()
    monkeypatch.setattr(_PRINCIPAL, lambda **_: principal())
    monkeypatch.setattr(_GATE, lambda **_: principal())
    layer = build_service_layer(SfxPorts(memberships=members()))
    names = sorted(COMMAND_TYPES)
    member = "scenario_id"

    def body(name: str, door: str) -> bytes:
        return encode({**sample(name, door), member: "x" * MAX_INPUT_BYTES})  # type: ignore[arg-type]

    # An unknown member is refused only after the size, so every command can carry the long one.
    over_mcp = await _call_all(layer, [(name, _arguments(name, body(name, "MCP"))) for name in names])

    for name, answer in zip(names, over_mcp, strict=True):
        over_api = await asyncio.to_thread(via_api, layer, name, body(name, "STUDIO"), principal(), workspace=WORKSPACE)
        assert answer == over_api, name
        assert answer["sfx.error"]["code"] == "sfx.input.too_large", name


async def test_an_unknown_member_does_not_pass_the_caller_check() -> None:
    body = (await _call_all(build_service_layer(SfxPorts()), [("sfx.open_scenario", {"zz_unknown": 1})]))[0]

    assert body["wire_error"].startswith("MCP_PRINCIPAL_REQUIRED"), body


async def test_an_unknown_member_passes_the_platform_call_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    require_fastmcp()
    monkeypatch.setattr(_PRINCIPAL, lambda **_: principal())
    monkeypatch.setattr(_GATE, lambda **_: principal())
    admitted: list[object] = []

    @asynccontextmanager
    async def admission(limit: object) -> AsyncIterator[None]:
        admitted.append(limit)
        yield

    monkeypatch.setattr("intergrax.applications._shared.mcp_server_engine.optional_mcp_call_admission", admission)

    body = (await _call_all(build_service_layer(SfxPorts()), [("sfx.open_scenario", {"zz_unknown": 1})]))[0]

    assert len(admitted) == 1
    assert body["sfx.error"]["code"] == "sfx.validation.failed", body


_INVALID = "sfx.policy.context_invalid"
#: A text that names no mode or level has its own code; every other value here is not even a text.
_CONTEXT_REFUSAL = {
    str({"mode": "NO_SUCH_MODE"}): "sfx.policy.mode_unknown",
    str({"level": "L9"}): "sfx.policy.level_unknown",
}
_WRONG_CONTEXT: list[dict[str, Any]] = [
    {"mode": 5},
    {"mode": {"a": 1}},
    {"mode": None},
    {"mode": "NO_SUCH_MODE"},
    {"level": 7},
    {"level": ["L0"]},
    {"level": "L9"},
    {"workspace": 3},
    {"workspace": {"id": WORKSPACE}},
]


@pytest.mark.parametrize("operation_id", ["sfx.validate", "sfx.open_scenario"])
async def test_a_wrong_request_context_is_refused_in_the_sfx_form(
    operation_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_fastmcp()
    monkeypatch.setattr(_PRINCIPAL, lambda **_: principal())
    monkeypatch.setattr(_GATE, lambda **_: principal())
    layer = build_service_layer(SfxPorts(memberships=members()))
    valid = _arguments(operation_id, encode(sample(operation_id, "MCP")))

    bodies = await _call_all(layer, [(operation_id, {**valid, **wrong}) for wrong in _WRONG_CONTEXT])

    assert [body["sfx.error"]["code"] for body in bodies] == [
        _CONTEXT_REFUSAL.get(str(wrong), _INVALID) for wrong in _WRONG_CONTEXT
    ]


async def test_an_artifact_tool_refuses_every_wrong_argument_in_the_sfx_form(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    require_fastmcp()
    monkeypatch.setattr(_PRINCIPAL, lambda **_: principal())
    monkeypatch.setattr(_GATE, lambda **_: principal())
    content = encode(sample("sfx.validate", "MCP")).decode()
    marker = "value-of-the-caller"
    wrong: list[dict[str, Any]] = [
        {},
        {"content": {"held": marker}},
        {"content": [marker]},
        {"content": 5},
        {"content": None},
        {"content": content, "zz_unknown": marker},
    ]
    calls = [(name, arguments) for name in ("sfx.validate", "sfx.show", "sfx.canonicalize") for arguments in wrong]

    bodies = await _call_all(build_service_layer(SfxPorts()), calls)

    for (name, arguments), body in zip(calls, bodies, strict=True):
        assert body["sfx.error"]["code"] == "sfx.validation.failed", (name, arguments, body)
        assert body["sfx.error"]["pointer"] == "/content"
        assert marker not in json.dumps(body)
    assert marker not in caplog.text


async def test_a_wrong_argument_does_not_pass_the_caller_check() -> None:
    calls: list[tuple[str, dict[str, Any]]] = [
        ("sfx.validate", {"content": 5}),
        ("sfx.validate", {}),
        ("sfx.open_scenario", {"mode": 5}),
    ]
    for body in await _call_all(build_service_layer(SfxPorts()), calls):
        assert body["wire_error"].startswith("MCP_PRINCIPAL_REQUIRED"), body


async def test_an_unauthenticated_call_gets_the_platform_refusal() -> None:
    """Accepted deviation OD-SFX-27: the platform gate answers before the SFX tool runs."""
    require_fastmcp()
    content = encode(sample("sfx.validate", "MCP"))

    body = await _call("sfx.validate", content)

    assert body["wire_error"].startswith("MCP_PRINCIPAL_REQUIRED"), body


async def test_a_large_result_is_withheld_whole_by_the_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accepted deviation OD-SFX-27: the API returns the result, the platform bound of MCP does not."""
    require_fastmcp()
    monkeypatch.setattr(_PRINCIPAL, lambda **_: principal())
    monkeypatch.setattr(_GATE, lambda **_: principal())
    data = sample("sfx.canonicalize", "MCP")
    data["constraints"] = ["x" * 1000] * 1200
    content = encode(data)

    body = await _call("sfx.canonicalize", content)
    over_api = await asyncio.to_thread(
        via_api, build_service_layer(SfxPorts()), "sfx.canonicalize", content, principal()
    )

    assert "sfx.error" not in over_api
    assert set(body) == {"wire_error"}
    assert body["wire_error"].startswith("MCP_RESULT_BOUND_EXCEEDED"), body["wire_error"][:200]
