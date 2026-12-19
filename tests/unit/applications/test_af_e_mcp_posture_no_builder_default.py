# © Artur Czarnecki. All rights reserved.

"""AF-E (T-IGX-076-A) — MCP server builders take the wiring posture from the host, never a default."""

from __future__ import annotations

import inspect

import pytest
from intergrax.scaffold import new_application, new_application_product
from intergrax.scaffold.agent_catalog import resolve_agent_specs
from intergrax.scaffold.application_names import ScaffoldApplicationNames
from intergrax.scaffold.canonical_host_templates import render_canonical_mcp_server_py

from local_workspace_application.mcp.server import build_local_workspace_mcp_server

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _names() -> ScaffoldApplicationNames:
    return ScaffoldApplicationNames.resolve("posture_probe")


def _posture_parameter(builder: object) -> inspect.Parameter:
    return inspect.signature(builder).parameters["fails_closed"]  # type: ignore[arg-type]


def test_local_workspace_mcp_builder_requires_host_posture() -> None:
    assert _posture_parameter(build_local_workspace_mcp_server).default is inspect.Parameter.empty


def test_scaffolded_mcp_builder_requires_host_posture() -> None:
    names = _names()
    source = render_canonical_mcp_server_py(names, resolve_agent_specs(["echo"]))
    namespace: dict[str, object] = {"__name__": "scaffolded_mcp_server"}
    exec(compile(source, "scaffolded_mcp_server.py", "exec"), namespace)

    builder = namespace[f"build_{names.short}_mcp_server"]

    assert _posture_parameter(builder).default is inspect.Parameter.empty


@pytest.mark.parametrize(
    "factory_source",
    [new_application._factory_py, new_application_product.factory_py],
    ids=["lab", "product"],
)
def test_scaffolded_host_factory_passes_wiring_posture_to_mcp(factory_source) -> None:
    names = _names()
    source = factory_source(names)
    call = source.split(f"mcp = build_{names.short}_mcp_server(", 1)[1].split("extra_lifespans", 1)[0]

    assert "fails_closed=wiring_fails_closed(env)," in call
    assert "from intergrax.applications._shared.wiring_posture import wiring_fails_closed" in source
    compile(source, "scaffolded_factory.py", "exec")
