"""T-IGX-203-A: LKW sync/intake enqueues carry the persisted originating principal."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
from intergrax.fastapi_core.context import update_request_context
from intergrax.fastapi_core.middleware.request_context import RequestContextMiddleware
from intergrax.queueing.contracts.task_queue import TaskHandle
from intergrax.tools.registry.wiring import ToolWiringContext

from local_workspace_application.workspaces.request_principal import (
    bind_request_principal,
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


def test_request_principal_is_bound_only_inside_the_request() -> None:
    app = FastAPI()
    app.router.dependencies.append(Depends(bind_request_principal))

    def _authenticate(request: Request) -> None:
        update_request_context(request, tenant_id="t-1", user_id="user-1")

    @app.get("/who", dependencies=[Depends(_authenticate)])
    def _who() -> dict[str, str | None]:
        return {"principal": current_request_principal_id()}

    app.add_middleware(RequestContextMiddleware)

    assert TestClient(app).get("/who").json() == {"principal": "user-1"}
    assert current_request_principal_id() is None
