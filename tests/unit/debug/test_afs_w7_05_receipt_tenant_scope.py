# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05: the delivery ledger has no tenant, so an authenticated tenant cannot read it."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.debug.router import create_debug_router
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.runtime.nexus.tracing.in_memory_trace_store import InMemoryRunTraceStore
from intergrax.runtime.notifications.deliveries.delivery_ledger import InMemoryDeliveryLedger

pytestmark = pytest.mark.unit

_ROUTES = ["/debug/notifications/receipts", "/debug/notifications/dead-letters"]


def _client(harness_auth: HarnessAuthState | None) -> TestClient:
    ledger = InMemoryDeliveryLedger()
    ledger.record_success(destination="ops@tenant-b", task_id="task-of-tenant-b", channel="webhook", attempts=1)
    app = FastAPI()
    if harness_auth is not None:
        app.state.harness_auth = harness_auth
    app.include_router(create_debug_router(trace_store=InMemoryRunTraceStore(), delivery_ledger=ledger))
    return TestClient(app)


@pytest.mark.parametrize("path", _ROUTES)
def test_authenticated_tenant_caller_is_refused(path: str) -> None:
    client = _client(
        HarnessAuthState(api_key_principal_tenant_id="tenant-a", require_api_key=True, resolved_api_key="secret")
    )

    response = client.get(path, headers={"X-Api-Key": "secret"})

    assert response.status_code == 403, response.text
    assert "task-of-tenant-b" not in response.text


@pytest.mark.parametrize("path", _ROUTES)
@pytest.mark.parametrize(
    "harness_auth",
    [None, HarnessAuthState(require_api_key=False, resolved_api_key=None, identity_provider=None)],
)
def test_unauthenticated_development_mode_is_unchanged(path: str, harness_auth: HarnessAuthState | None) -> None:
    response = _client(harness_auth).get(path)

    assert response.status_code == 200, response.text
    assert response.json()["count"] == (1 if path.endswith("receipts") else 0)
