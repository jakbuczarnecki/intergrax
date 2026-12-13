# © Artur Czarnecki. All rights reserved.

"""WL-K1-A-07 / Q-RC-03: the LKW sync worker is drained by the hosted shutdown controller."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from intergrax.applications._shared.queue_active_work import DeferredAppActiveWorkController
from intergrax.queueing.contracts.task_queue import TaskExecutionIdentity, TaskRequest, TaskStatus
from intergrax.queueing.worker.registry import mark_background_task_without_external_side_effects
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)

from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.hosting import foreground as foreground_module
from local_workspace_application.hosting.foreground import run_local_workspace_hosted_application
from local_workspace_application.serving.workspace_routes import mount_managed_workspace_routes
from local_workspace_application.tests.lkw_ac3_projection import (
    create_lkw_hosted_test_process_composition,
)
from local_workspace_application.workspaces.repository import ManagedWorkspaceRepository
from local_workspace_application.workspaces.sync_runtime import build_managed_workspace_sync_runtime
from local_workspace_application.workspaces.sync_service import ManagedWorkspaceSyncService

pytestmark = [pytest.mark.unit]

_TASK = "test.drain.task"


class _Out(BaseModel):
    done: bool = True


class _Executor:
    async def execute(self, task: object) -> object:
        _ = task
        return type("R", (), {"metadata": {}})()


def _runtime():
    store = ProcessRestartQualificationDocumentStore()
    repo = ManagedWorkspaceRepository(store)
    runtime = build_managed_workspace_sync_runtime(
        document_store=store,
        sync_service=ManagedWorkspaceSyncService(repo, _Executor()),  # type: ignore[arg-type]
        repository=repo,
    )
    entered = threading.Event()
    release = threading.Event()

    def handler(**_kwargs: object) -> object:
        entered.set()
        release.wait(10)
        return ToolExecutionResult.ok(_Out())

    runtime.registry.register(_TASK, mark_background_task_without_external_side_effects(handler))
    return runtime, entered, release


def _request(run_id: str) -> TaskRequest:
    return TaskRequest(
        tenant_id="t1",
        run_id=run_id,
        task_name=_TASK,
        payload=b"{}",
        identity=TaskExecutionIdentity(principal_id="user-test"),
    )


def _controller(runtime) -> DeferredAppActiveWorkController:
    app = SimpleNamespace(state=SimpleNamespace(queue_active_work_sources=(runtime.worker,)))
    return DeferredAppActiveWorkController(lambda: app, cancel_grace_seconds=0.2)


def test_shutdown_drains_in_flight_task_and_refuses_new_claims() -> None:
    runtime, entered, release = _runtime()
    queue = runtime.message_bus
    first = queue.enqueue(_request("run-1"))
    runtime.worker.start()
    try:
        assert entered.wait(5)
        controller = _controller(runtime)

        async def scenario() -> None:
            assert controller.active_work_count() > 0
            await controller.stop_intake()
            late = queue.enqueue(_request("run-2"))
            threading.Timer(0.3, release.set).start()
            await asyncio.wait_for(controller.wait_for_idle(), 5)
            assert controller.active_work_count() == 0
            assert queue.get_status(first) is TaskStatus.SUCCEEDED
            time.sleep(0.6)  # several poll intervals: a closed intake must not claim the late row
            assert queue.get_status(late) is TaskStatus.PENDING

        asyncio.run(scenario())
    finally:
        release.set()
        assert runtime.worker.stop() is True


def test_task_exceeding_the_grace_period_stays_counted_and_is_not_abandoned() -> None:
    runtime, entered, release = _runtime()
    queue = runtime.message_bus
    handle = queue.enqueue(_request("run-1"))
    runtime.worker.start()
    try:
        assert entered.wait(5)
        controller = _controller(runtime)

        async def scenario() -> None:
            await controller.cancel_active_work()
            # Cancellation is cooperative: the handler is still running, so the shutdown is forced.
            assert controller.active_work_count() > 0
            assert queue.get_status(handle) is TaskStatus.RUNNING

        asyncio.run(scenario())
    finally:
        release.set()
    assert runtime.worker.stop() is True
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED


def test_mounted_app_registers_its_owned_sync_worker_as_active_work_source() -> None:
    store = ProcessRestartQualificationDocumentStore()
    repo = ManagedWorkspaceRepository(store)
    app = FastAPI()
    mount_managed_workspace_routes(
        app,
        task_executor=_Executor(),  # type: ignore[arg-type]
        settings=LocalWorkspaceBackendSettings.from_env(),
        repository=repo,
    )
    runtime = app.state.lkw_managed_workspace_sync_runtime
    assert app.state.queue_active_work_sources == (runtime.worker,)


def test_foreground_runner_hands_the_hosted_shutdown_a_controller_over_the_built_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_build(*, on_app_built=None, **_kwargs: object) -> object:  # noqa: ANN001
        captured["on_app_built"] = on_app_built
        return object()

    def _fake_run(profile: object, **kwargs: object) -> object:
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(foreground_module, "build_local_workspace_hosted_profile", _fake_build)
    monkeypatch.setattr(foreground_module, "run_hosted_application", _fake_run)
    run_local_workspace_hosted_application(process_composition=create_lkw_hosted_test_process_composition())

    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    factory = kwargs.get("active_work_controller_factory")
    assert callable(factory)
    controller = factory()
    assert controller.active_work_count() == 0  # before the app is built: idle

    stopped: list[bool] = []
    source = SimpleNamespace(
        stop_intake=lambda: stopped.append(True),
        in_flight_count=lambda: 1,
        wait_idle=lambda _timeout: True,
    )
    on_app_built = captured["on_app_built"]
    assert callable(on_app_built)
    on_app_built(SimpleNamespace(state=SimpleNamespace(queue_active_work_sources=(source,))))
    assert controller.active_work_count() == 1
    asyncio.run(controller.stop_intake())
    assert stopped == [True]
