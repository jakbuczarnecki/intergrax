# © Artur Czarnecki. All rights reserved.

"""Tenant residuals: default debug intake, organization worker intake, harness run route, context catalog."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications.harness.lab_fastapi import mount_harness_routes
from intergrax.context.bootstrap import bootstrap_context_catalog
from intergrax.context.registry import clear_context_plugin_catalog, list_context_plugin_ids
from intergrax.debug.app import create_debug_app
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.lab.organization_worker import create_organization_worker_lab_app

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_KEY = {"X-Api-Key": "k"}
_INTAKE = "/debug/interactions/intake"
_PAYLOAD = {"message": "hello", "capability": "demo"}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INTERGRAX_HARNESS_API_KEY", raising=False)
    monkeypatch.delenv("INTERGRAX_HARNESS_TENANT_ID", raising=False)


def _authenticated(app: FastAPI, tenant_id: str) -> TestClient:
    app.state.harness_auth = HarnessAuthState(
        resolved_api_key="k",
        require_api_key=True,
        api_key_principal_tenant_id=tenant_id,
    )
    return TestClient(app, headers=_KEY)


def _stopping_execution() -> MagicMock:
    execution = MagicMock()
    execution.execute = AsyncMock(side_effect=RuntimeError("stop after admission"))
    return execution


@pytest.fixture(params=["debug_app", "organization_worker"])
def intake_app(request: pytest.FixtureRequest, tmp_path: Path) -> FastAPI:
    if request.param == "debug_app":
        return create_debug_app(
            registry=MagicMock(),
            host_execution=MagicMock(),
            checkpoints_db_path=tmp_path / "cp.db",
        )
    return create_organization_worker_lab_app(checkpoints_db_path=tmp_path / "cp.db")


@pytest.mark.parametrize(
    "payload",
    [_PAYLOAD, {**_PAYLOAD, "tenant_id": "victim"}],
    ids=["unnamed", "payload_only"],
)
def test_default_intake_has_no_default_tenant(intake_app: FastAPI, payload: dict[str, str]) -> None:
    response = TestClient(intake_app).post(_INTAKE, json=payload)

    assert response.status_code == 422, response.text
    assert response.json()["detail"] == "tenant_id_required"


def test_default_intake_refuses_a_payload_tenant_other_than_the_bound_one(intake_app: FastAPI) -> None:
    response = TestClient(intake_app).post(_INTAKE, params={"tenant": "t1"}, json={**_PAYLOAD, "tenant_id": "victim"})

    assert response.status_code == 400, response.text


def test_default_intake_refuses_a_foreign_tenant_of_a_principal(intake_app: FastAPI) -> None:
    response = _authenticated(intake_app, "tenant-a").post(_INTAKE, params={"tenant": "victim"}, json=_PAYLOAD)

    assert response.status_code == 403, response.text


def test_default_intake_binds_the_principal_tenant(intake_app: FastAPI) -> None:
    response = _authenticated(intake_app, "tenant-a").post(_INTAKE, params={"execute": "false"}, json=_PAYLOAD)

    assert response.status_code == 200, response.text
    assert response.json()["tenant_id"] == "tenant-a"


def _harness_app(*, require_authenticated_principal: bool) -> tuple[FastAPI, MagicMock]:
    app = FastAPI()
    execution = _stopping_execution()
    mount_harness_routes(
        app,
        host_execution=execution,
        registry=MagicMock(),
        prefix="/v1/h",
        require_authenticated_principal=require_authenticated_principal,
    )
    return app, execution


@pytest.mark.parametrize("body", [_PAYLOAD, {**_PAYLOAD, "tenant_id": " "}], ids=["missing", "blank"])
def test_harness_run_has_no_default_tenant(body: dict[str, str]) -> None:
    app, execution = _harness_app(require_authenticated_principal=False)

    response = TestClient(app).post("/v1/h/run", json=body)

    assert response.status_code == 422, response.text
    execution.execute.assert_not_awaited()


def test_harness_run_refuses_an_unauthenticated_tenant() -> None:
    app, execution = _harness_app(require_authenticated_principal=True)

    response = TestClient(app).post("/v1/h/run", json={**_PAYLOAD, "tenant_id": "victim"})

    assert response.status_code == 401, response.text
    execution.execute.assert_not_awaited()


def test_harness_run_refuses_a_foreign_tenant() -> None:
    app, execution = _harness_app(require_authenticated_principal=True)

    response = _authenticated(app, "tenant-a").post("/v1/h/run", json={**_PAYLOAD, "tenant_id": "victim"})

    assert response.status_code in (400, 403), response.text
    execution.execute.assert_not_awaited()


def test_shipped_context_plugin_returns_after_the_catalog_is_cleared() -> None:
    bootstrap_context_catalog()
    clear_context_plugin_catalog()

    bootstrap_context_catalog()

    assert "intergrax.builtin" in list_context_plugin_ids()
