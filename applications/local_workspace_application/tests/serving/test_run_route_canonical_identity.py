# © Artur Czarnecki. All rights reserved.

"""The run route hands the executor the canonical identity its tenant authority resolved."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.runtime.task.task import Task, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)

from local_workspace_application.host.task_executor import LocalWorkspaceTaskExecutor
from local_workspace_application.serving.fastapi_router import mount_local_workspace_routes
from local_workspace_application.serving.tenant_authority import lkw_request_identity

_HOST_TENANT = "host-bound-tenant"
_RUN = "/v1/local_workspace/run"


def _client(executor: AsyncMock) -> TestClient:
    app = FastAPI()
    mount_local_workspace_routes(
        app,
        task_executor=executor,
        registry=AsyncMock(),
        host_bound_tenant_id=_HOST_TENANT,
    )
    return TestClient(app)


def _executor() -> AsyncMock:
    executor = AsyncMock(spec=LocalWorkspaceTaskExecutor)
    executor.execute = AsyncMock(
        return_value=TaskResult(
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
            answer="ok",
            agent_id="local_search",
            metadata={},
        )
    )
    return executor


@pytest.mark.unit
def test_host_bound_tenant_reaches_the_task_canonical_identity() -> None:
    executor = _executor()
    response = _client(executor).post(
        _RUN,
        json={"tenant_id": _HOST_TENANT, "message": "find", "capability": "local.workspace.search"},
    )

    assert response.status_code == 200, response.text
    task: Task = executor.execute.await_args.args[0]
    assert task.tenant_id == _HOST_TENANT
    assert task.canonical_identity == lkw_request_identity(_HOST_TENANT, task.user_id)


@pytest.mark.unit
def test_conflicting_body_tenant_is_still_refused_and_never_executed() -> None:
    executor = _executor()
    response = _client(executor).post(
        _RUN,
        json={"tenant_id": "foreign-tenant", "message": "find", "capability": "local.workspace.search"},
    )

    assert response.status_code == 400
    assert "tenant_id_conflicts_with_authority" in response.text
    executor.execute.assert_not_awaited()
