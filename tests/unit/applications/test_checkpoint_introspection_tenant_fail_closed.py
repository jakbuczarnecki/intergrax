# © Artur Czarnecki. All rights reserved.

"""Checkpoint introspection never reads a defaulted tenant (T-IGX-186-A)."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from intergrax.applications._shared.checkpoint_introspection_routes import (
    create_checkpoint_introspection_router,
)
from intergrax.applications._shared.harness_auth import HarnessAuthState
from intergrax.fastapi_core.context import RequestContext

pytestmark = pytest.mark.unit

_PATH = "/v1/tasks/task-1/checkpoints"


class _RecordingReader:
    def __init__(self) -> None:
        self.tenants: list[str] = []

    def list_for_task(self, task_id: str, tenant_id: str) -> list[object]:
        self.tenants.append(tenant_id)
        return []


def _client(reader: _RecordingReader, *, authenticated: str | None = None) -> TestClient:
    app = FastAPI()
    app.include_router(create_checkpoint_introspection_router(reader, fails_closed=False))
    if authenticated is not None:

        @app.middleware("http")
        async def _bind_context(request: Request, call_next):
            request.state.context = RequestContext(
                request_id="r-1",
                path=request.url.path,
                method=request.method,
                tenant_id=authenticated,
                user_id=None,
                auth=None,
            )
            return await call_next(request)

    return TestClient(app)


@pytest.fixture(autouse=True)
def _no_harness_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INTERGRAX_HARNESS_API_KEY", raising=False)


@pytest.mark.parametrize("query", ["", "?tenant_id=", "?tenant_id=%20%20"])
def test_request_without_tenant_is_refused_before_any_read(query: str) -> None:
    reader = _RecordingReader()

    response = _client(reader).get(_PATH + query)

    assert response.status_code == 422
    assert reader.tenants == []


def test_explicit_tenant_is_read() -> None:
    reader = _RecordingReader()

    response = _client(reader).get(_PATH + "?tenant_id=tenant-a")

    assert response.status_code == 200
    assert reader.tenants == ["tenant-a"]


def test_authenticated_tenant_is_used_without_query() -> None:
    reader = _RecordingReader()

    response = _client(reader, authenticated="tenant-a").get(_PATH)

    assert response.status_code == 200
    assert reader.tenants == ["tenant-a"]


def test_query_conflicting_with_authenticated_tenant_is_refused() -> None:
    reader = _RecordingReader()

    response = _client(reader, authenticated="tenant-a").get(_PATH + "?tenant_id=tenant-b")

    assert response.status_code == 400
    assert reader.tenants == []


def _keyed_client(reader: _RecordingReader) -> TestClient:
    app = FastAPI()
    app.state.harness_auth = HarnessAuthState(
        resolved_api_key="k",
        require_api_key=True,
        api_key_principal_tenant_id="tenant-a",
    )
    app.include_router(create_checkpoint_introspection_router(reader))
    return TestClient(app)


def test_keyed_caller_cannot_read_another_tenant() -> None:
    reader = _RecordingReader()

    response = _keyed_client(reader).get(_PATH + "?tenant_id=tenant-b", headers={"X-Api-Key": "k"})

    assert response.status_code == 400
    assert reader.tenants == []


def test_keyed_caller_reads_its_own_tenant_without_query() -> None:
    reader = _RecordingReader()

    response = _keyed_client(reader).get(_PATH, headers={"X-Api-Key": "k"})

    assert response.status_code == 200
    assert reader.tenants == ["tenant-a"]


def test_default_router_refuses_unauthenticated_tenant_assertion() -> None:
    reader = _RecordingReader()
    app = FastAPI()
    app.include_router(create_checkpoint_introspection_router(reader))

    response = TestClient(app).get(_PATH + "?tenant_id=tenant-b")

    assert response.status_code == 401
    assert reader.tenants == []
