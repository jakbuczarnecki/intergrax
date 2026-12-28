# © Artur Czarnecki. All rights reserved.

"""PC-2 and PC-4 on the composed MCP server, where platform gates wrap every SFX tool."""

from __future__ import annotations

import json
from typing import Any

import pytest
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.parity.samples import encode, sample

from scenario_studio_application.mcp.server import build_sfx_mcp_server, tool_name
from scenario_studio_application.tests.parity.doors import require_fastmcp, via_api
from scenario_studio_application.tests.support import harness_auth, principal

pytestmark = pytest.mark.unit

_PRINCIPAL = "intergrax.applications._shared.mcp_harness_principal.resolve_mcp_caller_principal"
_GATE = "intergrax.applications._shared.mcp_server_engine.require_mcp_caller_principal"


async def _call(operation_id: str, content: bytes) -> dict[str, Any]:
    fastmcp = require_fastmcp()
    server = build_sfx_mcp_server(
        layer=build_service_layer(SfxPorts()),
        harness_auth=harness_auth(),
        host_tenant_id="tenant-a",
        host_execution=object(),  # type: ignore[arg-type]
        registry=object(),  # type: ignore[arg-type]
    )
    async with fastmcp.Client(server) as client:
        result = await client.call_tool(tool_name(operation_id), {"content": content.decode()}, raise_on_error=False)
    text = result.content[0].text
    return {"wire_error": text} if result.is_error else json.loads(text)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="GAP platform MCP: mcp_server_engine gates custom tools and answers MCP_PRINCIPAL_REQUIRED, not sfx.error",
)
async def test_an_unauthenticated_call_gets_the_sfx_error() -> None:
    require_fastmcp()
    content = encode(sample("sfx.validate", "MCP"))

    body = await _call("sfx.validate", content)

    assert "sfx.error" in body, body
    assert body["sfx.error"]["code"] == "sfx.policy.principal_required"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="GAP platform MCP: results are bounded at 1 MiB, SFX accepts 5 MiB (mcp_wire_errors.py:84)",
)
def test_a_large_result_is_returned_as_on_the_api(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    require_fastmcp()
    monkeypatch.setattr(_PRINCIPAL, lambda **_: principal())
    monkeypatch.setattr(_GATE, lambda **_: principal())
    data = sample("sfx.canonicalize", "MCP")
    data["constraints"] = ["x" * 1000] * 1200
    content = encode(data)

    over_api = via_api(build_service_layer(SfxPorts()), "sfx.canonicalize", content, principal())

    assert asyncio.run(_call("sfx.canonicalize", content)) == over_api
