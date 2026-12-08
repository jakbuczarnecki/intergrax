# © Artur Czarnecki. All rights reserved.

"""W-19: managed workspace, task control and MCP surfaces of the strict LKW host bind one tenant."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from secrets import token_hex
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from fastmcp import Client
from fastmcp.exceptions import ToolError
from intergrax.applications._shared import mcp_harness_principal, mcp_nexus_server

from local_workspace_application.host.background_worker_main import (
    activate_local_workspace_reference_production_authority,
)
from local_workspace_application.host.continuation_state import main as initialize_continuation_state
from local_workspace_application.host.main import create_local_workspace_process_app
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.mcp import server as mcp_server_module
from local_workspace_application.tests.host.test_strict_host_boot import _boot, strict_configuration

__all__ = ["strict_configuration"]

_TENANT = "lkw-boot-tenant"
_FOREIGN = "another-tenant"
_WORKSPACES = "/v1/local_workspace/workspaces"
_EVIDENCE = "/v1/local_workspace/qualification/functional_evidence"
_TASKS = "/v1/tasks"


def _configure_api_key(monkeypatch: pytest.MonkeyPatch) -> str:
    api_key = token_hex(16)
    monkeypatch.setenv("LOCAL_WORKSPACE_BACKEND_BOOTSTRAP_API_KEY", api_key)
    monkeypatch.setenv("LOCAL_WORKSPACE_BACKEND_BOOTSTRAP_TENANT_ID", _TENANT)
    monkeypatch.setenv("LOCAL_WORKSPACE_BACKEND_BOOTSTRAP_USER_ID", "operator")
    return api_key


def _evidence_query(tenant_id: str) -> dict[str, str]:
    return {"tenant_id": tenant_id, "task_id": "task-1", "run_id": "run-1"}


def test_strict_managed_routes_with_api_keys_require_and_bind_the_key_tenant(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api_key = _configure_api_key(monkeypatch)
    assert initialize_continuation_state(["api"]) == 0
    keyed = {"x-api-key": api_key}

    with TestClient(_boot()) as client:
        anonymous = (
            client.get(_WORKSPACES, headers={"X-Tenant-Id": _TENANT}),
            client.post(_WORKSPACES, json={"tenant_id": _TENANT, "name": "w"}),
            client.get(_EVIDENCE, params=_evidence_query(_TENANT)),
        )
        foreign = (
            client.get(_WORKSPACES, headers={**keyed, "X-Tenant-Id": _FOREIGN}),
            client.post(_WORKSPACES, json={"tenant_id": _FOREIGN, "name": "w"}, headers=keyed),
            client.get(_EVIDENCE, params=_evidence_query(_FOREIGN), headers=keyed),
        )
        own = client.get(_WORKSPACES, headers=keyed)

    assert [response.status_code for response in anonymous] == [401, 401, 401]
    assert [response.status_code for response in foreign] == [400, 400, 400]
    assert all("tenant_id_conflicts_with_authority" in response.text for response in foreign)
    assert own.status_code == 200


def test_strict_background_task_status_binds_the_key_tenant(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api_key = _configure_api_key(monkeypatch)
    assert initialize_continuation_state(["api"]) == 0
    status_url = "/v1/local_workspace/proof/background-task/status/kafka/task-1"

    with TestClient(_boot()) as client:
        anonymous = client.get(status_url, params={"tenant_id": _TENANT})
        foreign = client.get(status_url, params={"tenant_id": _FOREIGN}, headers={"x-api-key": api_key})

    assert anonymous.status_code == 401
    assert foreign.status_code == 400
    assert "tenant_id_conflicts_with_authority" in foreign.text


def test_strict_managed_routes_without_api_keys_admit_only_the_host_tenant(strict_configuration: Path) -> None:
    assert initialize_continuation_state(["api"]) == 0

    with TestClient(_boot()) as client:
        by_header = client.get(_WORKSPACES, headers={"X-Tenant-Id": _FOREIGN})
        by_body = client.post(_WORKSPACES, json={"tenant_id": _FOREIGN, "name": "w"})
        host = client.get(_WORKSPACES)

    assert by_header.status_code == 400
    assert by_body.status_code == 400
    assert host.status_code == 200


def test_strict_task_control_requires_a_principal_and_binds_the_host_tenant(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness_key = token_hex(16)
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", harness_key)
    monkeypatch.delenv("INTERGRAX_HARNESS_TENANT_ID", raising=False)
    assert initialize_continuation_state(["api"]) == 0
    keyed = {"x-api-key": harness_key}
    run = {"tenant_id": _FOREIGN, "message": "hello", "capability": "local.workspace.search"}
    control = {"tenant_id": _FOREIGN, "run_id": "run-1", "mutation_id": "m-1"}

    with TestClient(_boot()) as client:
        anonymous = (
            client.post(f"{_TASKS}/run-async", json=run),
            client.get(f"{_TASKS}/task-1/status"),
            client.post(f"{_TASKS}/task-1/cancel", json=control),
        )
        foreign = (
            client.post(f"{_TASKS}/run-async", json=run, headers=keyed),
            client.post(f"{_TASKS}/task-1/cancel", json=control, headers=keyed),
        )
        own_status = client.get(f"{_TASKS}/task-1/status", headers=keyed)

    assert [response.status_code for response in anonymous] == [401, 401, 401]
    assert [response.status_code for response in foreign] == [400, 400]
    assert all("conflicts with authenticated principal" in response.text for response in foreign)
    assert own_status.status_code not in (401, 403)


async def test_strict_mcp_run_agent_binds_the_host_tenant(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness_key = token_hex(16)
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", harness_key)
    monkeypatch.delenv("INTERGRAX_HARNESS_TENANT_ID", raising=False)
    assert initialize_continuation_state(["api"]) == 0
    build_server = mcp_server_module.build_local_workspace_mcp_server
    servers: list[object] = []
    executed_tenants: list[str] = []

    def _build_server(**kwargs: object) -> object:
        servers.append(build_server(**kwargs))
        return servers[-1]

    async def _execute(*args: object, **kwargs: object) -> dict[str, object]:
        executed_tenants.append(str(kwargs["tenant_id"]))
        return {}

    headers: dict[str, str] = {}
    monkeypatch.setattr(mcp_server_module, "build_local_workspace_mcp_server", _build_server)
    monkeypatch.setattr(mcp_nexus_server, "execute_mcp_agent_task", _execute)
    monkeypatch.setattr(
        mcp_harness_principal,
        "_starlette_request_from_fastmcp",
        lambda: SimpleNamespace(headers=headers),
    )
    settings = replace(LocalWorkspaceBackendSettings.from_env(), include_mcp=True)
    composition, _ = activate_local_workspace_reference_production_authority(settings)
    app = create_local_workspace_process_app(process_composition=composition, settings=settings)

    with TestClient(app):
        async with Client(servers[0]) as client:
            with pytest.raises(ToolError):
                await client.call_tool("run_agent", {"message": "hello"})
            headers["X-Api-Key"] = harness_key
            with pytest.raises(ToolError):
                await client.call_tool("run_agent", {"message": "hello", "tenant_id": _FOREIGN})
            assert executed_tenants == []
            await client.call_tool("run_agent", {"message": "hello"})

    assert executed_tenants == [_TENANT]
