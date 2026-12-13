# © Artur Czarnecki. All rights reserved.

"""ECS-X-PRODV-R1 LKW-1: an injected sync runtime belongs to its owner, not to the mount."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)

from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.serving.workspace_routes import mount_managed_workspace_routes
from local_workspace_application.workspaces.repository import ManagedWorkspaceRepository
from local_workspace_application.workspaces.sync_runtime import build_managed_workspace_sync_runtime
from local_workspace_application.workspaces.sync_service import ManagedWorkspaceSyncService

pytestmark = [pytest.mark.unit]

_APP_ROOT = Path(__file__).resolve().parents[2]


class _Executor:
    async def execute(self, task: object) -> object:
        _ = task
        return type("R", (), {"metadata": {}})()


def _mount_with_injected_runtime():
    store = ProcessRestartQualificationDocumentStore()
    repo = ManagedWorkspaceRepository(store)
    runtime = build_managed_workspace_sync_runtime(
        document_store=store,
        sync_service=ManagedWorkspaceSyncService(repo, _Executor()),  # type: ignore[arg-type]
        repository=repo,
    )
    app = FastAPI()
    mount_managed_workspace_routes(
        app,
        task_executor=_Executor(),  # type: ignore[arg-type]
        settings=LocalWorkspaceBackendSettings.from_env(),
        repository=repo,
        sync_runtime=runtime,
    )
    return app, runtime


def test_mount_neither_starts_stops_nor_registers_a_runtime_it_does_not_own() -> None:
    app, runtime = _mount_with_injected_runtime()
    assert app.state.lkw_managed_workspace_sync_runtime is runtime
    assert not hasattr(app.state, "queue_active_work_sources")
    cls = type(runtime)
    with patch.object(cls, "start") as start, patch.object(cls, "stop") as stop, TestClient(app):
        pass
    start.assert_not_called()
    stop.assert_not_called()


def test_the_owner_of_an_injected_runtime_can_register_it_as_its_own_drain_source() -> None:
    app, runtime = _mount_with_injected_runtime()
    app.state.queue_active_work_sources = (runtime.worker,)
    assert app.state.queue_active_work_sources == (runtime.worker,)


def test_no_hosted_path_injects_a_sync_runtime() -> None:
    """The hosted API process builds its runtime inside the mount (owned, registered, started, stopped there)."""
    offenders: list[str] = []
    for relative in ("host/factory.py", "hosting/foreground.py", "hosting/runtime.py", "hosting/profile.py"):
        path = _APP_ROOT / relative
        if not path.exists():
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.keyword) and node.arg == "sync_runtime":
                offenders.append(f"{relative}:{node.value.lineno}")
    assert offenders == []
