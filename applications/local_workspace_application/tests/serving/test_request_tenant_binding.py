# © Artur Czarnecki. All rights reserved.

"""W-19: the rule bound at composition is the one every request is resolved with."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from local_workspace_application.serving.tenant_authority import (
    LkwTenantAuthority,
    bind_lkw_tenant_authority,
    resolve_lkw_request_tenant,
)

pytestmark = pytest.mark.unit


def _client(authority: LkwTenantAuthority | None) -> TestClient:
    app = FastAPI()
    if authority is not None:
        bind_lkw_tenant_authority(app, authority)

    @app.get("/tenant")
    def tenant(request: Request, tenant_id: str | None = None) -> str:
        return resolve_lkw_request_tenant(request, tenant_id)

    return TestClient(app)


def test_bound_host_rule_admits_its_tenant_and_rejects_another() -> None:
    client = _client(LkwTenantAuthority(host_bound_tenant_id="host-tenant"))

    own = client.get("/tenant", params={"tenant_id": "host-tenant"})
    unnamed = client.get("/tenant")
    foreign = client.get("/tenant", params={"tenant_id": "other-tenant"})

    assert (own.json(), unnamed.json()) == ("host-tenant", "host-tenant")
    assert foreign.status_code == 400
    assert foreign.json()["detail"] == "tenant_id_conflicts_with_authority"


def test_bound_rule_requiring_a_principal_rejects_an_anonymous_request() -> None:
    client = _client(LkwTenantAuthority("host-tenant", require_authenticated_principal=True))

    assert client.get("/tenant", params={"tenant_id": "host-tenant"}).status_code == 401


def test_app_without_a_bound_rule_stays_a_laboratory_app() -> None:
    client = _client(None)

    assert client.get("/tenant", params={"tenant_id": "lab-tenant"}).json() == "lab-tenant"
    assert client.get("/tenant").status_code == 400
