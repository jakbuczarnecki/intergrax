# © Artur Czarnecki. All rights reserved.

"""Dashboard reads of governance and operations data need a tenant; host liveness does not."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared.product_observability_dashboard_routes import (
    create_product_observability_dashboard_router,
)
from intergrax.applications._shared.product_observability_dashboard_wiring import (
    resolve_product_observability_dashboard_wiring,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.http_auth.harness_auth import HarnessAuthState

pytestmark = pytest.mark.unit

_KEY = {"X-Api-Key": "dashboard-key"}
_REPO_ROOT = Path(__file__).resolve().parents[3]
_TENANT_READS = ("/ops/dashboard/unified", "/ops/dashboard/governance")


def _client(*, tenant_id: str | None, wire_identity: bool = True) -> TestClient:
    wiring = resolve_product_observability_dashboard_wiring(
        ApplicationEnvironmentProfile.product_defaults(),
        repo_root=_REPO_ROOT,
    )
    assert wiring.router is not None
    app = FastAPI()
    if wire_identity:
        app.state.harness_auth = HarnessAuthState(
            identity_provider=None,
            require_api_key=True,
            resolved_api_key="dashboard-key",
            api_key_principal_tenant_id=tenant_id,
        )
    app.include_router(wiring.router)
    return TestClient(app)


@pytest.mark.parametrize("path", _TENANT_READS)
@pytest.mark.parametrize("tenant_id", [None, "", "  "])
def test_a_caller_without_a_tenant_reads_no_dashboard_data(path: str, tenant_id: str | None) -> None:
    response = _client(tenant_id=tenant_id).get(path, headers=_KEY)

    assert response.status_code in (401, 403)
    assert "dashboard" not in response.json() and "governance" not in response.json()


@pytest.mark.parametrize("path", _TENANT_READS)
def test_a_host_without_identity_serves_no_dashboard_data(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INTERGRAX_HARNESS_API_KEY", raising=False)

    assert _client(tenant_id=None, wire_identity=False).get(path).status_code == 401


@pytest.mark.parametrize("path", _TENANT_READS)
def test_an_anonymous_caller_is_refused(path: str) -> None:
    assert _client(tenant_id="tenant-a").get(path).status_code == 401


@pytest.mark.parametrize("path", _TENANT_READS)
def test_a_tenant_caller_reads_the_dashboard(path: str) -> None:
    assert _client(tenant_id="tenant-a").get(path, headers=_KEY).status_code == 200


def test_host_liveness_carries_no_tenant_data_and_stays_open() -> None:
    response = _client(tenant_id=None).get("/ops/dashboard/health")

    assert response.status_code == 200
    assert set(response.json()) == {"status", "host_id"}


def _host_client(*, host_tenant_id: str, caller_tenant_id: str, operator_tenant_id: str = "") -> TestClient:
    wiring = resolve_product_observability_dashboard_wiring(
        ApplicationEnvironmentProfile.product_defaults(),
        repo_root=_REPO_ROOT,
    )
    assert wiring.dashboard is not None
    app = FastAPI()
    app.state.harness_auth = HarnessAuthState(
        identity_provider=None,
        require_api_key=True,
        resolved_api_key="dashboard-key",
        api_key_principal_tenant_id=caller_tenant_id,
    )
    app.include_router(
        create_product_observability_dashboard_router(
            dashboard=wiring.dashboard,
            host_tenant_id=host_tenant_id,
            operator_tenant_id=operator_tenant_id,
        )
    )
    return TestClient(app)


@pytest.mark.parametrize("path", _TENANT_READS)
def test_a_caller_of_another_tenant_than_the_host_is_refused(path: str) -> None:
    response = _host_client(host_tenant_id="tenant-a", caller_tenant_id="tenant-b").get(path, headers=_KEY)

    assert response.status_code == 403
    assert response.json() == {"detail": "host_tenant_mismatch"}


@pytest.mark.parametrize("path", _TENANT_READS)
@pytest.mark.parametrize("host_tenant_id", ["tenant-a", ""], ids=["own-tenant", "host-without-tenant"])
def test_the_host_tenant_and_a_host_without_one_keep_reading(path: str, host_tenant_id: str) -> None:
    client = _host_client(host_tenant_id=host_tenant_id, caller_tenant_id="tenant-a")

    assert client.get(path, headers=_KEY).status_code == 200


@pytest.mark.parametrize("path", _TENANT_READS)
def test_the_tenant_owning_the_shown_diagnostics_keeps_reading(path: str) -> None:
    client = _host_client(host_tenant_id="tenant-a", caller_tenant_id="app-a", operator_tenant_id="app-a")

    assert client.get(path, headers=_KEY).status_code == 200
