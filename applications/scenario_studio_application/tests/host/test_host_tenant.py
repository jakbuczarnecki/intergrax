# © Artur Czarnecki. All rights reserved.

"""One host serves one tenant (OD-AF-94 point 1): start-up, both doors and the operator commands."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, NoReturn

import pytest
from agents.scenario_factory.services.operations import COMMAND_TYPES, SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime, build_harness_host_runtime
from intergrax.runtime.task.host_tenant_gate import HostTenantRefused
from intergrax.runtime.task.task import Task

from scenario_studio_application.host import approval_rights, factory, membership
from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.mcp.server import sfx_mcp_tools, tool_name
from scenario_studio_application.serving.api_v1 import register_sfx_routes, route_path
from scenario_studio_application.tests.support import API_KEY, FakeIdentityProvider, bearer, harness_auth, principal

pytestmark = pytest.mark.unit

_HOST = "tenant-a"
_REFUSED = "sfx.policy.host_tenant_mismatch"
_OPERATIONS = sorted(item.operation_id for item in SERVICE_CATALOG.operations)


def _settings(host_tenant_id: str = _HOST) -> ScenarioStudioApplicationSettings:
    return ScenarioStudioApplicationSettings(include_mcp=False, host_tenant_id=host_tenant_id)


def _reached(*_args: object, **_kwargs: object) -> NoReturn:
    raise AssertionError("a foreign tenant reached the service layer")


@pytest.mark.parametrize("host_tenant_id", ["", "  "])
def test_a_host_without_a_tenant_does_not_start(host_tenant_id: str) -> None:
    with pytest.raises(RuntimeError, match="SCENARIO_STUDIO_HOST_TENANT_ID"):
        create_scenario_studio_application(settings=_settings(host_tenant_id), identity_provider=FakeIdentityProvider())


def test_the_tool_wiring_and_execution_gate_are_bound_to_the_host_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[HarnessHostRuntime] = []

    def spy(*args: Any, **kwargs: Any) -> HarnessHostRuntime:
        built.append(build_harness_host_runtime(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(factory, "build_harness_host_runtime", spy)
    create_scenario_studio_application(settings=_settings(), identity_provider=FakeIdentityProvider())

    (runtime,) = built
    assert runtime.env_wiring.tool_wiring.wiring_context.tenant_id == _HOST
    task = Task(tenant_id="tenant-b", user_id="user-1", message="m")
    with pytest.raises(HostTenantRefused):
        asyncio.run(runtime.execution.execute(task))


@pytest.mark.parametrize("key_tenant", ["tenant-b", "tenant-a,tenant-b"])
def test_an_api_key_of_another_or_several_tenants_stops_the_start(
    monkeypatch: pytest.MonkeyPatch, key_tenant: str
) -> None:
    # Without a key no caller can use one, and the platform reads no tenant for it.
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", API_KEY)
    monkeypatch.setenv("INTERGRAX_HARNESS_TENANT_ID", key_tenant)
    with pytest.raises(RuntimeError, match="INTERGRAX_HARNESS_TENANT_ID"):
        create_scenario_studio_application(settings=_settings(), identity_provider=FakeIdentityProvider())


def test_every_api_operation_refuses_another_tenant_before_the_service_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("scenario_studio_application.serving.api_v1.invoke", _reached)
    app = create_scenario_studio_application(settings=_settings(), identity_provider=FakeIdentityProvider())
    with TestClient(app) as client:
        for operation_id in _OPERATIONS:
            response = client.post(route_path(operation_id), content=b"{}", headers=bearer("tenant-b"))
            assert response.status_code == 403, operation_id
            assert response.json()["sfx.error"]["code"] == _REFUSED, operation_id


def test_every_mcp_tool_refuses_another_tenant_with_the_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("scenario_studio_application.mcp.server.invoke", _reached)
    monkeypatch.setattr(
        "intergrax.applications._shared.mcp_harness_principal.resolve_mcp_caller_principal",
        lambda **_: principal(tenant_id="tenant-b"),
    )
    layer = build_service_layer(SfxPorts())
    tools = sfx_mcp_tools(layer, harness_auth(), host_tenant_id=_HOST)
    app_client = _api_client()
    for operation_id in _OPERATIONS:
        tool = tools[tool_name(operation_id)]
        # An artifact tool takes the document; a command tool takes members, all omitted here.
        over_mcp = asyncio.run(tool() if operation_id in COMMAND_TYPES else tool(content="{}"))  # type: ignore[arg-type]
        over_api = app_client.post(route_path(operation_id), content=b"{}", headers=bearer("tenant-b"))
        assert over_mcp == over_api.json(), operation_id
        assert over_api.json()["sfx.error"]["code"] == _REFUSED, operation_id


def _api_client() -> TestClient:
    app = FastAPI()
    register_sfx_routes(app, build_service_layer(SfxPorts()), harness_auth(), host_tenant_id=_HOST)
    return TestClient(app)


@pytest.mark.parametrize("command", [membership, approval_rights])
@pytest.mark.parametrize("host_tenant_id", ["", _HOST])
def test_the_operator_commands_act_only_for_the_host_tenant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: object, host_tenant_id: str
) -> None:
    monkeypatch.setenv("SCENARIO_STUDIO_HOST_TENANT_ID", host_tenant_id)
    monkeypatch.setenv("SCENARIO_STUDIO_DATA_DIR", str(tmp_path))
    main = getattr(command, "main")
    with pytest.raises(SystemExit) as refused:
        main(["--tenant", "tenant-b", "--workspace", "ws-1", "--principal", "user-1"])
    assert refused.value.code == 2
    assert not list(tmp_path.iterdir())
