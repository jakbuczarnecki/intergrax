# © Artur Czarnecki. All rights reserved.

"""NT-WF-A07: LKW serving rejects a request without a tenant; it never becomes 'default'."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_workspace_application.serving.fastapi_router import mount_local_workspace_routes

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "tenant_fields",
    [{}, {"tenant_id": None}, {"tenant_id": ""}, {"tenant_id": "   "}],
    ids=["missing", "null", "empty", "whitespace"],
)
def test_run_without_tenant_is_rejected_before_execution(tenant_fields: dict[str, object]) -> None:
    executor = MagicMock()
    executor.execute = AsyncMock()
    app = FastAPI()
    mount_local_workspace_routes(app, task_executor=executor, registry=MagicMock())

    response = TestClient(app, raise_server_exceptions=False).post(
        "/v1/local_workspace/run",
        json={"message": "hello", "capability": "local.workspace.search", **tenant_fields},
    )

    assert response.status_code == 422
    executor.execute.assert_not_awaited()
