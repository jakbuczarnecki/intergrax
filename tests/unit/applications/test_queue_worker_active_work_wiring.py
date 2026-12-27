# © Artur Czarnecki. All rights reserved.

"""WL-K1-A-07 / Q-RC-03: the queue worker wiring registers an active-work source and a controller drains it."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from intergrax.applications._shared.queue_active_work import (
    DeferredAppActiveWorkController,
    active_work_controller_for_sources,
)
from intergrax.applications._shared.queue_worker_wiring import QueueWorkerWiring
from intergrax.background_tasks.active_work import ActiveWorkSource, BackgroundActiveWorkController
from intergrax.fastapi_core.execution.adapters.in_flight_adapter import (
    InFlightExecutionAdapter,
    QueueIntakeClosedError,
)

pytestmark = pytest.mark.unit


class _BlockingAdapter:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.started: list[str] = []

    async def start_execution(self, request) -> None:  # noqa: ANN001
        self.started.append(request.run_id)
        self.entered.set()
        await asyncio.to_thread(self.release.wait, 5)

    def shutdown(self, wait: bool = True) -> None:
        return


def _request(run_id: str = "r1"):
    return SimpleNamespace(run_id=run_id)


def test_gate_is_active_work_source_and_counts_in_flight() -> None:
    async def scenario() -> None:
        inner = _BlockingAdapter()
        gate = InFlightExecutionAdapter(inner)
        assert isinstance(gate, ActiveWorkSource)
        assert gate.in_flight_count() == 0
        task = asyncio.create_task(gate.start_execution(_request()))
        await asyncio.to_thread(inner.entered.wait, 5)
        assert gate.in_flight_count() == 1
        assert gate.wait_idle(0.01) is False
        inner.release.set()
        await task
        assert gate.in_flight_count() == 0
        assert gate.wait_idle(0.01) is True

    asyncio.run(scenario())


def test_stop_intake_refuses_new_work_and_never_runs_it() -> None:
    async def scenario() -> None:
        inner = _BlockingAdapter()
        gate = InFlightExecutionAdapter(inner)
        gate.stop_intake()
        with pytest.raises(QueueIntakeClosedError):
            await gate.start_execution(_request("late"))
        assert inner.started == []
        assert gate.in_flight_count() == 0

    asyncio.run(scenario())


def test_gate_counts_failed_dispatch_back_to_zero() -> None:
    class _Failing:
        async def start_execution(self, request) -> None:  # noqa: ANN001
            raise RuntimeError("boom")

        def shutdown(self, wait: bool = True) -> None:
            return

    gate = InFlightExecutionAdapter(_Failing())
    with pytest.raises(RuntimeError):
        asyncio.run(gate.start_execution(_request()))
    assert gate.in_flight_count() == 0


def test_controller_sees_active_work_through_wiring_sources() -> None:
    async def scenario() -> None:
        inner = _BlockingAdapter()
        gate = InFlightExecutionAdapter(inner)
        wiring = QueueWorkerWiring(execution_adapter=gate, active_work_sources=(gate,))
        controller = active_work_controller_for_sources(wiring.active_work_sources)
        assert isinstance(controller, BackgroundActiveWorkController)
        task = asyncio.create_task(gate.start_execution(_request()))
        await asyncio.to_thread(inner.entered.wait, 5)
        assert controller.active_work_count() == 1
        await controller.stop_intake()
        with pytest.raises(QueueIntakeClosedError):
            await gate.start_execution(_request("late"))
        inner.release.set()
        await task
        await controller.wait_for_idle()
        assert controller.active_work_count() == 0

    asyncio.run(scenario())


def test_no_sources_gives_no_controller() -> None:
    assert active_work_controller_for_sources(()) is None


def test_deferred_controller_reads_sources_from_app_state() -> None:
    async def scenario() -> None:
        holder: dict[str, FastAPI] = {}
        deferred = DeferredAppActiveWorkController(lambda: holder.get("app"))
        assert deferred.active_work_count() == 0
        await deferred.stop_intake()
        inner = _BlockingAdapter()
        gate = InFlightExecutionAdapter(inner)
        app = FastAPI()
        app.state.queue_active_work_sources = (gate,)
        holder["app"] = app
        task = asyncio.create_task(gate.start_execution(_request()))
        await asyncio.to_thread(inner.entered.wait, 5)
        assert deferred.active_work_count() == 1
        await deferred.stop_intake()
        with pytest.raises(QueueIntakeClosedError):
            await gate.start_execution(_request("late"))
        inner.release.set()
        await task
        await deferred.wait_for_idle()
        assert deferred.active_work_count() == 0

    asyncio.run(scenario())


def test_wire_optional_queue_execution_registers_source_in_every_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    from unittest.mock import MagicMock

    from intergrax.applications._shared import queue_worker_wiring as mod
    from intergrax.applications._shared.production_queue_resolver import ProductionQueueBackend

    celery_stub = types.ModuleType("celery")
    celery_stub.Celery = MagicMock()
    monkeypatch.setitem(sys.modules, "celery", celery_stub)
    monkeypatch.setattr("intergrax.runtime.task.worker_bootstrap.create_nexus_celery_worker_app", lambda **_k: object())
    monkeypatch.setattr(
        "intergrax.queueing.providers.celery.celery_task_queue.CeleryTaskQueue", lambda app, **_kw: object()
    )
    monkeypatch.setattr(mod, "QueuedHostTaskExecutionAdapter", lambda queue, run_service, **_kw: _BlockingAdapter())

    kv = MagicMock()
    for enabled in (True, False):
        wiring = mod.wire_optional_queue_execution(
            enabled=enabled,
            host_execution=MagicMock(),
            registry=MagicMock(),
            run_service=MagicMock(),
            queue_backend=ProductionQueueBackend.CELERY if enabled else None,
            kv_store=kv,
            causal_evidence_persistence=MagicMock(),
            production_mode=False,
        )
        assert wiring.active_work_sources == (wiring.execution_adapter,)
        assert isinstance(wiring.execution_adapter, InFlightExecutionAdapter)
