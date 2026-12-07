# © Artur Czarnecki. All rights reserved.

"""Fail-closed hosts: no client-supplied tenant and no foreign async handle (T-IGX-340-A)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared import identity_wiring, interaction_wiring
from intergrax.applications._shared.async_task_dispatch import InMemoryAsyncTaskIndex
from intergrax.applications._shared.harness_auth import HarnessAuthState
from intergrax.applications._shared.harness_task_routes import mount_canonical_harness_task_routes
from intergrax.applications._shared.sqlite_async_task_index import SqliteAsyncTaskIndex
from intergrax.applications._shared.task_control_wiring import wire_harness_task_control
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.integrations.contracts.identity_provider import IdentityUser
from intergrax.runtime.interactions.router import create_interaction_intake_router
from intergrax.runtime.interactions.verification.contract import NullInboundRequestVerifier
from intergrax.runtime.task.task import Task

from attestation_demo.serving.fastapi_router import mount_attestation_demo_routes
from intergrax_assistant_application.serving.fastapi_router import mount_intergrax_assistant_routes
from lab_application.serving.fastapi_router import mount_lab_routes
from poc_template_application.serving.fastapi_router import mount_poc_template_routes
from research_application.serving.fastapi_router import mount_research_routes

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_RUN = {"message": "hello", "capability": "demo"}
_KEY = {"X-Api-Key": "k"}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INTERGRAX_HARNESS_API_KEY", raising=False)
    monkeypatch.delenv("INTERGRAX_HARNESS_TENANT_ID", raising=False)
    monkeypatch.setenv("INTERGRAX_DURABLE_QUEUE", "memory")


def _executor() -> MagicMock:
    executor = MagicMock()
    executor.execute = AsyncMock(side_effect=RuntimeError("stop after admission"))
    return executor


def _task_app(tenant_id: str, index: InMemoryAsyncTaskIndex) -> TestClient:
    app = FastAPI()
    app.state.harness_auth = HarnessAuthState(
        resolved_api_key="k",
        require_api_key=True,
        api_key_principal_tenant_id=tenant_id,
    )
    mount_canonical_harness_task_routes(
        app,
        task_executor=_executor(),
        host_execution=MagicMock(),
        async_index=index,
        require_authenticated_principal=True,
    )
    return TestClient(app)


def test_async_status_is_visible_to_the_owning_tenant_only() -> None:
    index = InMemoryAsyncTaskIndex()
    with _task_app("tenant-a", index) as owner, _task_app("tenant-b", index) as other:
        task_id = owner.post("/v1/tasks/run-async", json=_RUN, headers=_KEY).json()["task_id"]

        own = owner.get(f"/v1/tasks/{task_id}/status", headers=_KEY).json()
        foreign = other.get(f"/v1/tasks/{task_id}/status", headers=_KEY).json()

    assert own["status"] != "not_found"
    assert foreign == {"task_id": task_id, "status": "not_found"}


def test_durable_index_keeps_the_handle_tenant(tmp_path: Path) -> None:
    index = SqliteAsyncTaskIndex(tmp_path / "index.db")
    task = Task(tenant_id="tenant-a", user_id="u", message="m")
    runner = MagicMock()
    runner.run_task = AsyncMock(side_effect=RuntimeError("stop"))

    async def _enqueue() -> None:
        await index.enqueue(runner, task)
        await asyncio.gather(*index._tasks.values(), return_exceptions=True)

    asyncio.run(_enqueue())

    handle = index.get(task.task_id)
    assert handle is not None
    assert handle.tenant_id == "tenant-a"


def _unwired_task_host(env: ApplicationEnvironmentProfile) -> TestClient:
    app = FastAPI()
    wire_harness_task_control(app, enabled=True, host_execution=MagicMock(), env=env)
    return TestClient(app)


def test_unwired_strict_host_never_binds_the_env_key_to_default_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "k")
    client = _unwired_task_host(ApplicationEnvironmentProfile.product_defaults())

    response = client.post("/v1/tasks/run-async", json=_RUN, headers=_KEY)

    assert response.status_code == 403, response.text


def test_unwired_strict_host_applies_its_identity_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = MagicMock()
    provider.verify_token.return_value = IdentityUser(user_id="user-a", tenant_id="tenant-a")
    monkeypatch.setattr(identity_wiring, "resolve_identity_provider_backend", lambda _profile: provider)
    client = _unwired_task_host(ApplicationEnvironmentProfile.product_defaults())
    bearer = {"Authorization": "Bearer token"}

    foreign = client.post("/v1/tasks/run-async", json={**_RUN, "tenant_id": "victim"}, headers=bearer)

    assert foreign.status_code == 400, foreign.text
    provider.verify_token.assert_called_with("token")


def _intake_client(env: ApplicationEnvironmentProfile, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(interaction_wiring, "create_inbound_verifier", lambda **_: NullInboundRequestVerifier())
    app = FastAPI()
    service = interaction_wiring.wire_interaction_intake_service(env=env, interaction_surface="lab_json")
    app.include_router(create_interaction_intake_router(service, execute_default=False))
    return TestClient(app)


@pytest.mark.parametrize(
    ("params", "payload"),
    [({"tenant": "victim"}, {}), ({}, {"tenant_id": "victim"})],
    ids=["query", "payload"],
)
def test_strict_intake_without_bound_tenant_refuses_client_tenant(
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    payload: dict[str, str],
) -> None:
    client = _intake_client(ApplicationEnvironmentProfile.product_defaults(), monkeypatch)

    response = client.post("/intake", params=params, json={"message": "hi", **payload})

    assert response.status_code == 401, response.text


@pytest.mark.parametrize(
    ("params", "payload"),
    [({"tenant": "victim"}, {}), ({}, {"tenant_id": "victim"})],
    ids=["query", "payload"],
)
def test_strict_intake_refuses_a_tenant_other_than_the_bound_one(
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    payload: dict[str, str],
) -> None:
    monkeypatch.setenv("INTERGRAX_HARNESS_TENANT_ID", "tenant-a")
    client = _intake_client(ApplicationEnvironmentProfile.product_defaults(), monkeypatch)

    response = client.post("/intake", params=params, json={"message": "hi", **payload})

    assert response.status_code == 400, response.text


def test_strict_intake_binds_the_host_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_HARNESS_TENANT_ID", "tenant-a")
    client = _intake_client(ApplicationEnvironmentProfile.product_defaults(), monkeypatch)

    response = client.post("/intake", json={"message": "hi", "team_id": "victim"})

    assert response.status_code == 200, response.text
    assert response.json()["tenant_id"] == "tenant-a"


def test_lab_intake_keeps_the_query_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _intake_client(ApplicationEnvironmentProfile.lab_defaults(), monkeypatch)

    response = client.post("/intake", params={"tenant": "t1"}, json={"message": "hi"})

    assert response.json()["tenant_id"] == "t1"


def _run_host(
    mount: Callable[..., object],
    env: ApplicationEnvironmentProfile,
    executor: MagicMock,
) -> TestClient:
    app = FastAPI()
    extra = {"boundary_event_buffer": MagicMock()} if mount is mount_attestation_demo_routes else {}
    mount(
        app,
        host_execution=executor,
        registry=MagicMock(),
        prefix="/v1/app",
        require_authenticated_principal=identity_wiring.bind_fail_closed_harness_identity(app, env),
        **extra,
    )
    return TestClient(app, raise_server_exceptions=False)


_RUN_ROUTES = [
    (mount_attestation_demo_routes, "/v1/app/poc/run"),
    (mount_intergrax_assistant_routes, "/v1/app/run"),
    (mount_poc_template_routes, "/v1/app/run"),
    (mount_lab_routes, "/v1/app/run"),
]


@pytest.mark.parametrize(("mount", "path"), _RUN_ROUTES)
def test_strict_run_route_refuses_unauthenticated_tenant(mount: Callable[..., object], path: str) -> None:
    executor = _executor()
    client = _run_host(mount, ApplicationEnvironmentProfile.product_defaults(), executor)

    response = client.post(path, json={**_RUN, "tenant_id": "victim"})

    assert response.status_code == 401, response.text
    executor.execute.assert_not_awaited()


@pytest.mark.parametrize(("mount", "path"), _RUN_ROUTES)
def test_strict_run_route_refuses_a_foreign_tenant(
    monkeypatch: pytest.MonkeyPatch,
    mount: Callable[..., object],
    path: str,
) -> None:
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "k")
    monkeypatch.setenv("INTERGRAX_HARNESS_TENANT_ID", "tenant-a")
    executor = _executor()
    client = _run_host(mount, ApplicationEnvironmentProfile.product_defaults(), executor)

    foreign = client.post(path, json={**_RUN, "tenant_id": "victim"}, headers=_KEY)

    assert foreign.status_code == 400, foreign.text
    executor.execute.assert_not_awaited()

    client.post(path, json={**_RUN, "tenant_id": "tenant-a"}, headers=_KEY)

    assert executor.execute.await_args.args[0].tenant_id == "tenant-a"


def test_strict_research_run_refuses_unauthenticated_tenant() -> None:
    executor = _executor()
    app = FastAPI()
    mount_research_routes(app, host_execution=executor, require_authenticated_principal=True)

    response = TestClient(app).post("/v1/research/run", json={"message": "hi", "tenant_id": "victim", "user_id": "u"})

    assert response.status_code == 401, response.text
    executor.execute.assert_not_awaited()


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        (ApplicationEnvironmentProfile.product_defaults(), "context_only"),
        (ApplicationEnvironmentProfile.lab_defaults(), "body_or_context"),
    ],
    ids=["product", "lab"],
)
def test_context_identity_source_is_forced_on_fail_closed_hosts(
    env: ApplicationEnvironmentProfile,
    expected: str,
) -> None:
    from intergrax.applications._shared.run_route_identity import fail_closed_identity_source

    assert fail_closed_identity_source(env, "body_or_context") == expected
