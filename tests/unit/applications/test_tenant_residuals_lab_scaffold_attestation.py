# © Artur Czarnecki. All rights reserved.

"""Tenant residuals: lab intake, scaffold run routes, boundary events, durable run-async (T-IGX-051-A)."""

from __future__ import annotations

import importlib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared import interaction_wiring
from intergrax.applications._shared.harness_auth import HarnessAuthState
from intergrax.applications._shared.harness_task_routes import mount_canonical_harness_task_routes
from intergrax.applications._shared.sqlite_async_task_index import SqliteAsyncTaskIndex
from intergrax.runtime.attestation.buffer import BoundaryEventBuffer
from intergrax.utils.attribute_access import optional
from tests.unit.scaffold.test_npsc2_canonical_scaffold_execution import _prepare_package

from attestation_demo.serving.fastapi_router import mount_attestation_demo_routes
from lab_application.host.factory import create_lab_application

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_KEY = {"X-Api-Key": "k"}
_RUN = {"message": "hello", "capability": "demo"}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INTERGRAX_HARNESS_API_KEY", raising=False)
    monkeypatch.delenv("INTERGRAX_HARNESS_TENANT_ID", raising=False)
    monkeypatch.setenv("INTERGRAX_DURABLE_QUEUE", "memory")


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


@pytest.mark.parametrize("path", ["/v1/interactions/intake", "/debug/interactions/intake"])
@pytest.mark.parametrize(
    ("params", "payload"),
    [({"tenant": "victim"}, {}), ({}, {"tenant_id": "victim"})],
    ids=["query", "payload"],
)
def test_fail_closed_lab_host_intake_refuses_client_tenant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    params: dict[str, str],
    payload: dict[str, str],
) -> None:
    monkeypatch.setattr(interaction_wiring, "wiring_fails_closed", lambda _env: True)
    app = create_lab_application(db_path=tmp_path / "lab.db", checkpoints_db_path=tmp_path / "cp.db")

    response = TestClient(app).post(path, params={"execute": "false", **params}, json={**_RUN, **payload})

    assert response.status_code == 401, response.text


@pytest.fixture(params=["lab", "product"])
def scaffold_host(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    profile = request.param
    target, pkg, short = _prepare_package(
        tmp_path,
        name=f"tenant_{profile}",
        profile=profile,
        port=8293,
        route_prefix=f"/v1/tenant_{profile}",
    )
    monkeypatch.syspath_prepend(str(target.parent))
    importlib.invalidate_caches()
    mount = optional(importlib.import_module(f"{pkg}.serving.fastapi_router"), f"mount_{short}_routes")

    def build(*, require_authenticated_principal: bool) -> tuple[FastAPI, MagicMock, str]:
        app = FastAPI()
        execution = _stopping_execution()
        mount(
            app,
            host_execution=execution,
            registry=MagicMock(),
            require_authenticated_principal=require_authenticated_principal,
        )
        return app, execution, f"/v1/tenant_{profile}/run"

    return build


def test_scaffold_route_refuses_unauthenticated_tenant(scaffold_host) -> None:
    app, execution, path = scaffold_host(require_authenticated_principal=True)

    response = TestClient(app).post(path, json={**_RUN, "tenant_id": "victim"})

    assert response.status_code == 401, response.text
    execution.execute.assert_not_awaited()


def test_scaffold_route_refuses_a_foreign_tenant(scaffold_host) -> None:
    app, execution, path = scaffold_host(require_authenticated_principal=True)

    response = _authenticated(app, "tenant-a").post(path, json={**_RUN, "tenant_id": "victim"})

    assert response.status_code in (400, 403), response.text
    execution.execute.assert_not_awaited()


def test_scaffold_route_binds_the_principal_tenant(scaffold_host) -> None:
    app, execution, path = scaffold_host(require_authenticated_principal=True)
    client = _authenticated(app, "tenant-a")

    with pytest.raises(RuntimeError, match="stop after admission"):
        client.post(path, json=_RUN)

    assert execution.execute.await_args.args[0].tenant_id == "tenant-a"


def test_scaffold_route_has_no_default_tenant(scaffold_host) -> None:
    app, execution, path = scaffold_host(require_authenticated_principal=False)

    response = TestClient(app).post(path, json=_RUN)

    assert response.status_code == 422, response.text
    execution.execute.assert_not_awaited()


def _boundary_app() -> FastAPI:
    buffer = MagicMock(spec=BoundaryEventBuffer)
    buffer.snapshot_for_run.return_value = [{"event_id": "e1", "run_id": "r1", "tenant_id": "tenant-a"}]
    app = FastAPI()
    mount_attestation_demo_routes(
        app,
        host_execution=MagicMock(),
        registry=MagicMock(),
        boundary_event_buffer=buffer,
        require_authenticated_principal=True,
    )
    return app


@pytest.mark.parametrize(("tenant_id", "count"), [("tenant-a", 1), ("tenant-b", 0)])
def test_boundary_events_are_visible_to_the_owning_tenant_only(tenant_id: str, count: int) -> None:
    client = _authenticated(_boundary_app(), tenant_id)

    response = client.get("/v1/attestation_demo/poc/runs/r1/boundary-events")

    assert response.status_code == 200, response.text
    assert response.json()["count"] == count
    assert len(response.json()["boundary_events"]) == count


def test_boundary_events_require_a_principal_on_fail_closed_hosts() -> None:
    response = TestClient(_boundary_app()).get("/v1/attestation_demo/poc/runs/r1/boundary-events")

    assert response.status_code == 401, response.text


def test_run_async_works_with_the_durable_index_and_stays_tenant_bound(tmp_path: Path) -> None:
    index = SqliteAsyncTaskIndex(tmp_path / "tasks.db")
    executor = _stopping_execution()

    def host(tenant_id: str) -> TestClient:
        app = FastAPI()
        mount_canonical_harness_task_routes(
            app,
            task_executor=executor,
            host_execution=MagicMock(),
            async_index=index,
            require_authenticated_principal=True,
        )
        return _authenticated(app, tenant_id)

    with host("tenant-a") as owner:
        accepted = owner.post("/v1/tasks/run-async", json={"message": "hi", "capability": "demo"})
        assert accepted.status_code == 200, accepted.text
        task_id = accepted.json()["task_id"]
        owned = owner.get(f"/v1/tasks/{task_id}/status").json()

    assert owned["status"] != "not_found"
    assert host("tenant-b").get(f"/v1/tasks/{task_id}/status").json()["status"] == "not_found"
