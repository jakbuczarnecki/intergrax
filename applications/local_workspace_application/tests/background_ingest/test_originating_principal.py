"""T-IGX-203-A: LKW sync/intake enqueues carry the persisted originating principal."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
from intergrax.fastapi_core.context import RequestContext
from intergrax.queueing.contracts.task_queue import TaskHandle
from intergrax.tools.registry.wiring import ToolWiringContext

from local_workspace_application.workspaces.request_principal import (
    LOCAL_PRINCIPAL_ENV,
    build_request_principal_binding,
    current_request_principal_id,
)
from local_workspace_application.workspaces.sync_enqueue import enqueue_managed_workspace_sync
from local_workspace_application.workspaces.sync_jobs import ManagedWorkspaceSyncJob

pytestmark = [pytest.mark.unit]


def _job() -> ManagedWorkspaceSyncJob:
    return ManagedWorkspaceSyncJob(tenant_id="t-1", workspace_id="w-1", source_id="s-1", operation_id="o-1")


def test_sync_enqueue_carries_originating_principal() -> None:
    bus = MagicMock()
    bus.enqueue.return_value = TaskHandle(task_id="q-1", provider="fake", tenant_id="t-1")
    enqueue_managed_workspace_sync(ToolWiringContext(message_bus=bus), _job(), principal_id="user-1")
    assert bus.enqueue.call_args.args[0].identity.principal_id == "user-1"


def test_sync_enqueue_refuses_record_without_principal() -> None:
    bus = MagicMock()
    with pytest.raises(RuntimeError, match="originating_principal_required"):
        enqueue_managed_workspace_sync(ToolWiringContext(message_bus=bus), _job(), principal_id=None)
    bus.enqueue.assert_not_called()


def _who(*, auth_configured: bool, user_id: str | None) -> str | None:
    app = FastAPI()
    binding = build_request_principal_binding(auth_configured=auth_configured, local_principal_id="op-local")
    app.router.dependencies.append(Depends(binding))

    def _authenticate(request: Request) -> None:
        request.state.context = RequestContext(
            request_id="req-1", tenant_id="t-1", user_id=user_id, path="/who", method="GET", auth=None
        )

    @app.get("/who", dependencies=[Depends(_authenticate)])
    def _route() -> dict[str, str | None]:
        return {"principal": current_request_principal_id()}

    return TestClient(app).get("/who").json()["principal"]


def test_authenticated_user_wins_over_the_local_principal() -> None:
    assert _who(auth_configured=True, user_id="user-1") == "user-1"


def test_http_without_any_auth_uses_the_operator_configured_principal() -> None:
    assert _who(auth_configured=False, user_id=None) == "op-local"


def test_http_with_auth_configured_never_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(LOCAL_PRINCIPAL_ENV, "op-local")
    assert _who(auth_configured=True, user_id=None) is None


def test_non_http_producer_uses_the_operator_configured_principal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(LOCAL_PRINCIPAL_ENV, "op-local")
    assert current_request_principal_id() == "op-local"
    monkeypatch.delenv(LOCAL_PRINCIPAL_ENV)
    assert current_request_principal_id() is None
    with pytest.raises(RuntimeError, match=LOCAL_PRINCIPAL_ENV):
        enqueue_managed_workspace_sync(ToolWiringContext(message_bus=MagicMock()), _job(), principal_id=None)
