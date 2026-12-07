# © Artur Czarnecki. All rights reserved.
"""T-IGX-076-A: MCP composition inherits host wiring_fails_closed posture."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from intergrax.applications._shared.harness_auth import HarnessAuthState
from intergrax.applications._shared.identity_wiring import resolve_mcp_composition_harness_auth
from intergrax.applications._shared.mcp_application_server import compose_application_mcp_server
from intergrax.applications._shared.mcp_harness_principal import McpIdentityCompositionError
from intergrax.applications._shared.mcp_identity_mode import McpIdentityMode
from intergrax.applications._shared.mcp_nexus_server import build_nexus_mcp_server
from intergrax.applications._shared.mcp_server_engine import (
    McpServerCompositionDeps,
    compose_mcp_server_from_definition,
    nexus_legacy_server_definition,
)
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.environment_profile.sub_profiles import IdentityProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.registry.agent_registry import AgentRegistry

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_LOCAL = McpIdentityMode.LOCAL_DEV_EXPLICIT


def _strict_fails_closed() -> bool:
    env = ApplicationEnvironmentProfile(
        application_profile=ApplicationProfile.LAB,
        execution_mode=ExecutionMode.STRICT,
    )
    return wiring_fails_closed(env)


def _host() -> AsyncMock:
    port = AsyncMock(spec=HostTaskExecutionPort)
    return port


def _compose_kwargs(*, fails_closed: bool) -> dict[str, object]:
    return {
        "display_name": "posture-mcp",
        "host_execution": _host(),
        "registry": AgentRegistry(),
        "default_capability": "demo.cap",
        "identity_mode": _LOCAL,
        "fails_closed": fails_closed,
    }


def test_wiring_fails_closed_strict_profile() -> None:
    assert _strict_fails_closed() is True


def test_compose_application_mcp_server_refuses_local_when_fails_closed() -> None:
    with pytest.raises(McpIdentityCompositionError):
        compose_application_mcp_server(**_compose_kwargs(fails_closed=True))


def test_build_nexus_mcp_server_refuses_local_when_fails_closed() -> None:
    with pytest.raises(McpIdentityCompositionError):
        build_nexus_mcp_server(
            name="posture-nexus",
            host_execution=_host(),
            registry=AgentRegistry(),
            default_capability="demo.cap",
            identity_mode=_LOCAL,
            fails_closed=True,
        )


def test_compose_mcp_server_from_definition_refuses_local_when_fails_closed() -> None:
    definition = nexus_legacy_server_definition(
        server_id="posture-engine",
        display_name="posture",
        default_capability="demo.cap",
        default_tenant_id="mcp",
        default_user_id="mcp-user",
        catalog_tool_ids=(),
        include_catalog_surface=False,
    )
    deps = McpServerCompositionDeps(
        host_execution=_host(),
        registry=AgentRegistry(),
        identity_mode=_LOCAL,
        fails_closed=True,
    )
    with pytest.raises(McpIdentityCompositionError):
        compose_mcp_server_from_definition(definition, deps)


_ENFORCING_AUTH = HarnessAuthState(
    identity_provider=None,
    require_api_key=True,
    resolved_api_key="unit-key",
    api_key_principal_tenant_id="tenant-a",
)


def _harness_bound_kwargs(harness_auth: HarnessAuthState | None) -> dict[str, object]:
    kwargs = _compose_kwargs(fails_closed=True)
    kwargs["identity_mode"] = McpIdentityMode.HARNESS_BOUND
    kwargs["harness_auth"] = harness_auth
    return kwargs


@pytest.mark.asyncio
async def test_strict_host_composes_with_harness_auth_and_still_verifies_the_caller() -> None:
    port = _host()
    mcp = build_nexus_mcp_server(
        name="posture-auth",
        host_execution=port,
        registry=AgentRegistry(),
        default_capability="demo.cap",
        fails_closed=True,
        harness_auth=_ENFORCING_AUTH,
    )
    async with Client(mcp) as client:
        with pytest.raises(ToolError, match="MCP_PRINCIPAL_REQUIRED"):
            await client.call_tool("run_agent", {"message": "x", "tenant_id": "victim"})
    port.execute.assert_not_awaited()


def test_strict_host_refuses_harness_auth_that_cannot_verify_a_caller() -> None:
    nothing = HarnessAuthState(identity_provider=None, require_api_key=False, resolved_api_key=None)
    with pytest.raises(McpIdentityCompositionError):
        compose_application_mcp_server(**_harness_bound_kwargs(nothing))


def test_host_composition_auth_follows_identity_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = IdentityProfile(require_api_key=True)
    monkeypatch.delenv(profile.api_key_env, raising=False)
    assert resolve_mcp_composition_harness_auth(profile) is None
    monkeypatch.setenv(profile.api_key_env, "unit-key")
    state = resolve_mcp_composition_harness_auth(profile)
    assert state is not None
    assert state.resolved_api_key == "unit-key"
    compose_application_mcp_server(**_harness_bound_kwargs(state))


def test_strict_posture_wiring_refuses_local_via_engine() -> None:
    definition = nexus_legacy_server_definition(
        server_id="posture-engine-strict",
        display_name="posture",
        default_capability="demo.cap",
        default_tenant_id="mcp",
        default_user_id="mcp-user",
        catalog_tool_ids=(),
        include_catalog_surface=False,
    )
    deps = McpServerCompositionDeps(
        host_execution=_host(),
        registry=AgentRegistry(),
        identity_mode=_LOCAL,
        fails_closed=_strict_fails_closed(),
    )
    with pytest.raises(McpIdentityCompositionError):
        compose_mcp_server_from_definition(definition, deps)
