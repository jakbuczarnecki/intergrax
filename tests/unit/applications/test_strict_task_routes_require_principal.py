# © Artur Czarnecki. All rights reserved.

"""A fail-closed host never lets an unauthenticated caller name a tenant (T-IGX-301-A)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared import harness_task_routes
from intergrax.applications._shared.harness_auth import HarnessAuthState
from intergrax.applications._shared.task_control_wiring import wire_harness_task_control
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_BODY = {"tenant_id": "victim", "message": "hello", "capability": "demo"}


@pytest.fixture(autouse=True)
def _no_harness_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INTERGRAX_HARNESS_API_KEY", raising=False)


@pytest.fixture
def executed(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    run = AsyncMock(return_value={"status": "accepted"})
    monkeypatch.setattr(harness_task_routes, "run_async_task_executor", run)
    monkeypatch.setattr(harness_task_routes, "get_async_status", AsyncMock(return_value={"status": "running"}))
    return run


def _client(env: ApplicationEnvironmentProfile, *, auth: HarnessAuthState | None = None) -> TestClient:
    app = FastAPI()
    if auth is not None:
        app.state.harness_auth = auth
    wire_harness_task_control(app, enabled=True, host_execution=MagicMock(), env=env)
    return TestClient(app)


@pytest.mark.parametrize(
    "auth",
    [None, HarnessAuthState(require_api_key=False)],
    ids=["identity_never_wired", "wired_without_authority"],
)
def test_strict_product_host_refuses_unauthenticated_tenant_assertion(
    executed: AsyncMock,
    auth: HarnessAuthState | None,
) -> None:
    client = _client(ApplicationEnvironmentProfile.product_defaults(), auth=auth)

    run = client.post("/v1/tasks/run-async", json=_BODY)
    status = client.get("/v1/tasks/task-1/status")

    assert run.status_code == 401
    assert status.status_code == 401
    executed.assert_not_awaited()


def test_strict_product_host_binds_keyed_caller_to_key_tenant(executed: AsyncMock) -> None:
    auth = HarnessAuthState(resolved_api_key="k", require_api_key=True, api_key_principal_tenant_id="tenant-a")
    client = _client(ApplicationEnvironmentProfile.product_defaults(), auth=auth)

    foreign = client.post("/v1/tasks/run-async", json=_BODY, headers={"X-Api-Key": "k"})
    own_body = {"message": "hello", "capability": "demo"}
    own = client.post("/v1/tasks/run-async", json=own_body, headers={"X-Api-Key": "k"})

    assert foreign.status_code in (400, 403, 409)
    assert own.status_code == 200
    assert executed.await_count == 1
    assert executed.await_args.args[1].tenant_id == "tenant-a"


def test_lab_host_keeps_local_development_behaviour(executed: AsyncMock) -> None:
    client = _client(ApplicationEnvironmentProfile.lab_defaults())

    response = client.post("/v1/tasks/run-async", json=_BODY)

    assert response.status_code == 200, response.text
    assert executed.await_args.args[1].tenant_id == "victim"
