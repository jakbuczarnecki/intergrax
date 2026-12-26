# © Artur Czarnecki. All rights reserved.

"""IIS-W4-02: a configured authority policy reaches the child execution ports."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared import (
    production_agent_capability_runtime,
    production_process_composition,
)

pytestmark = [pytest.mark.unit]


@pytest.mark.parametrize("runtime_config", [None, MagicMock()], ids=["unconfigured", "configured"])
def test_process_composition_hands_its_config_to_the_capability_runtime(
    monkeypatch: pytest.MonkeyPatch,
    runtime_config: MagicMock | None,
) -> None:
    build = MagicMock()
    monkeypatch.setattr(production_agent_capability_runtime, "build_production_agent_capability_runtime", build)

    production_process_composition.assemble_durable_production_process_composition(
        agent_platform_runtime=MagicMock(),
        application_composition=MagicMock(),
        runtime_config=runtime_config,
    )

    assert build.call_args.kwargs["runtime_config"] is runtime_config


@pytest.mark.parametrize("configured", [False, True])
def test_mcp_composition_hands_the_policy_to_the_catalog_port(
    monkeypatch: pytest.MonkeyPatch,
    configured: bool,
) -> None:
    pytest.importorskip("fastmcp")
    from intergrax.applications._shared import mcp_server_engine as engine
    from intergrax.applications._shared import production_catalog_tool_child_execution_wiring as wiring
    from intergrax.runtime.execution import authority

    policy = MagicMock()
    resolve = MagicMock(return_value=policy)
    build = MagicMock(side_effect=RuntimeError("port built"))
    monkeypatch.setattr(authority, "resolve_execution_authority_policy_from_runtime_config", resolve)
    monkeypatch.setattr(wiring, "build_production_catalog_tool_child_execution_port", build)
    deps = engine.McpServerCompositionDeps(
        host_execution=MagicMock(),
        registry=MagicMock(),
        tool_registry=MagicMock(),
        catalog_tool_invoker=MagicMock(),
        runtime_config=MagicMock() if configured else None,
    )
    definition = engine.nexus_legacy_server_definition(
        server_id="server",
        display_name="Server",
        default_capability="echo.basic",
        default_tenant_id="tenant-a",
        default_user_id="user-a",
        catalog_tool_ids=(),
        include_catalog_surface=True,
    )

    with pytest.raises(RuntimeError, match="port built"):
        engine.compose_mcp_server_from_definition(definition, deps)

    assert build.call_args.kwargs["authority_policy"] is (policy if configured else None)
