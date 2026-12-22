# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""`/runs` is bound to the authenticated caller: task identity and run ownership."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from intergrax.fastapi_core.app_factory import create_app
from intergrax.fastapi_core.auth.api_key import ApiKeyConfig, ApiKeyIdentity
from intergrax.fastapi_core.config import ApiConfig
from intergrax.fastapi_core.execution.models import ExecutionRequest
from intergrax.fastapi_core.protocol import ApiHeaders
from intergrax.fastapi_core.runs.models import RunStatus
from intergrax.fastapi_core.runs.store_memory import InMemoryRunStore
from intergrax.fastapi_core.runs.store_runtime import RuntimeRunStore
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_run_bridge import task_from_execution_request, task_to_execution_payload
from testing_support.builder import DummyRunStore

pytestmark = pytest.mark.unit

_CALLERS = {
    "key-a": ApiKeyIdentity(tenant_id="tenant-a", user_id="ua", scopes=("*",)),
    "key-b": ApiKeyIdentity(tenant_id="tenant-b", user_id="ub", scopes=("*",)),
    "key-no-tenant": ApiKeyIdentity(tenant_id="", user_id="ux", scopes=("*",)),
    "key-no-user": ApiKeyIdentity(tenant_id="tenant-a", user_id=None, scopes=("*",)),
}


class _RecordingAdapter:
    def __init__(self) -> None:
        self.requests: list[ExecutionRequest] = []

    async def start_execution(self, request: ExecutionRequest) -> None:
        self.requests.append(request)


def _app(adapter: _RecordingAdapter, store=None):
    return create_app(
        ApiConfig(
            run_store=store if store is not None else InMemoryRunStore(),
            execution_adapter=adapter,
            api_key_config=ApiKeyConfig(keys=_CALLERS),
        )
    )


def _client(app, key: str) -> TestClient:
    return TestClient(app, raise_server_exceptions=False, headers={ApiHeaders.API_KEY: key})


def _payload(tenant: str, user: str) -> dict[str, object]:
    return task_to_execution_payload(Task(tenant_id=tenant, user_id=user, message="m"))


@pytest.mark.parametrize(
    ("key", "tenant", "user"),
    [
        ("key-b", "tenant-a", "ua"),
        ("key-b", "tenant-a", "ub"),
        ("key-b", "tenant-b", "ua"),
        ("key-b", "tenant-b", ""),
        ("key-no-tenant", "tenant-a", "ux"),
        ("key-no-user", "tenant-a", "ua"),
    ],
)
def test_task_naming_another_identity_is_refused_before_a_run_exists(key: str, tenant: str, user: str) -> None:
    adapter, store = _RecordingAdapter(), InMemoryRunStore()
    response = _client(_app(adapter, store), key).post("/runs", json={"payload": _payload(tenant, user)})
    assert response.status_code == 403
    assert "tenant-a" not in response.text
    assert store._runs == {}
    assert adapter.requests == []


def test_task_naming_the_caller_is_accepted() -> None:
    adapter = _RecordingAdapter()
    response = _client(_app(adapter), "key-b").post("/runs", json={"payload": _payload("tenant-b", "ub")})
    assert response.status_code == 201
    assert len(adapter.requests) == 1


def _task_with_workspace() -> dict[str, object]:
    task = Task(tenant_id="tenant-b", user_id="ub", message="m", metadata={"workspace_id": "other"})
    return task_to_execution_payload(task)


@pytest.mark.parametrize(
    "payload",
    [
        _task_with_workspace(),
        {"message": "m", "metadata": {"workspace_id": "other"}},
        {"message": "m", "metadata": [["workspace_id", "other"]]},
        {"message": "m", "metadata": [["acp.session.v1", True]]},
        {"message": "m", "metadata": {"acp.session.v1": True}},
        {"message": "m", "metadata": "workspace_id"},
        {"message": "m", "metadata": []},
    ],
    ids=[
        "serialized-task",
        "payload-metadata",
        "pairs-workspace",
        "pairs-strategy",
        "payload-strategy",
        "string",
        "empty-list",
    ],
)
def test_caller_supplied_workspace_is_refused_before_a_run_exists(payload: dict[str, object]) -> None:
    adapter, store = _RecordingAdapter(), InMemoryRunStore()
    response = _client(_app(adapter, store), "key-b").post("/runs", json={"payload": payload})
    assert response.status_code == 422
    assert store._runs == {}
    assert adapter.requests == []


@pytest.mark.parametrize("store_type", [InMemoryRunStore, RuntimeRunStore])
def test_only_the_owner_tenant_reads_or_cancels_a_run(store_type) -> None:
    store = store_type()
    app = _app(_RecordingAdapter(), store)
    run_id = _client(app, "key-a").post("/runs", json={"payload": {}}).json()["run_id"]

    missing = _client(app, "key-b").get("/runs/does-not-exist")
    foreign_read = _client(app, "key-b").get(f"/runs/{run_id}")
    foreign_cancel = _client(app, "key-b").post(f"/runs/{run_id}/cancel")
    tenantless_read = _client(app, "key-no-tenant").get(f"/runs/{run_id}")

    assert missing.status_code == foreign_read.status_code == foreign_cancel.status_code == 404
    assert foreign_read.json() == foreign_cancel.json() == missing.json()
    assert tenantless_read.status_code == 404
    assert store.get(run_id).status == RunStatus.PENDING
    assert _client(app, "key-a").get(f"/runs/{run_id}").status_code == 200
    assert _client(app, "key-a").post(f"/runs/{run_id}/cancel").json()["status"] == "canceled"


def test_cancelling_a_finished_run_is_a_conflict() -> None:
    store = InMemoryRunStore()
    app = _app(_RecordingAdapter(), store)
    run_id = _client(app, "key-a").post("/runs", json={"payload": {}}).json()["run_id"]
    store.update_status(run_id, RunStatus.COMPLETED)
    assert _client(app, "key-a").post(f"/runs/{run_id}/cancel").status_code == 409


def test_a_store_that_records_no_owner_answers_nobody() -> None:
    app = _app(_RecordingAdapter(), DummyRunStore())
    run_id = _client(app, "key-a").post("/runs", json={"payload": {}}).json()["run_id"]
    assert _client(app, "key-a").get(f"/runs/{run_id}").status_code == 404
    assert _client(app, "key-a").post(f"/runs/{run_id}/cancel").status_code == 404


def _request(tenant: str, user: str | None, task_tenant: str, task_user: str) -> ExecutionRequest:
    return ExecutionRequest(
        run_id="run-1",
        tenant_id=tenant,
        user_id=user,
        input_payload=_payload(task_tenant, task_user),
        metadata={},
    )


def _background_identity(tenant: str) -> BackgroundExecutionIdentity:
    from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id, mint_task_id

    return BackgroundExecutionIdentity(
        tenant_id=tenant,
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(
    ("tenant", "user", "task_tenant", "task_user"),
    [
        ("tenant-b", "ub", "tenant-a", "ub"),
        ("tenant-a", "ub", "tenant-a", "ua"),
        ("tenant-a", None, "tenant-a", "ua"),
    ],
)
def test_bridge_refuses_a_task_naming_another_identity(
    background: bool, tenant: str, user: str | None, task_tenant: str, task_user: str
) -> None:
    identity = _background_identity(tenant) if background else None
    with pytest.raises(ValueError, match="mismatch"):
        task_from_execution_request(_request(tenant, user, task_tenant, task_user), execution_identity=identity)


@pytest.mark.parametrize("background", [False, True])
def test_bridge_accepts_a_task_naming_the_authoritative_identity(background: bool) -> None:
    identity = _background_identity("tenant-a") if background else None
    task = task_from_execution_request(_request("tenant-a", "ua", "tenant-a", "ua"), execution_identity=identity)
    assert (task.tenant_id, task.user_id) == ("tenant-a", "ua")
