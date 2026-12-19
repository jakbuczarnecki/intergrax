# © Artur Czarnecki. All rights reserved.

"""AFS-W3-04 drain negatives over the product controller and the real in-flight gate.

The shutdown executor is driven with ``BackgroundActiveWorkController`` over a real
``InFlightExecutionAdapter`` holding a request that never finishes within the drain window: new work
is refused while draining, the drain timeout is surfaced (not hung, not silent) and the in-flight
request is still counted, never dropped.
"""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
from intergrax.background_tasks.active_work import BackgroundActiveWorkController
from intergrax.fastapi_core.execution.adapters.in_flight_adapter import (
    InFlightExecutionAdapter,
    QueueIntakeClosedError,
)
from intergrax.hosting import ShutdownPolicy
from intergrax.hosting.shutdown import (
    HostedApplicationGlobalShutdownBudget,
    HostedApplicationShutdownExecutor,
    HostedApplicationShutdownPhase,
    HostedApplicationShutdownPhaseOutcome,
    ShutdownPhaseRecorder,
    build_shutdown_execution_snapshot,
)
from tests.unit.hosting.engine._fakes import FixedClock

pytestmark = pytest.mark.unit

_WAIT = 5.0


class _HeldAdapter:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.started: list[str] = []
        self.finished: list[str] = []

    async def start_execution(self, request) -> None:  # noqa: ANN001
        self.started.append(request.run_id)
        self.entered.set()
        await asyncio.to_thread(self.release.wait, _WAIT)
        self.finished.append(request.run_id)

    def shutdown(self, wait: bool = True) -> None:
        return


class _RealClock:
    def monotonic(self) -> float:
        return time.monotonic()


def _req(run_id: str):
    return SimpleNamespace(run_id=run_id)


async def _run_executor(policy: ShutdownPolicy, controller: BackgroundActiveWorkController):
    executor = HostedApplicationShutdownExecutor(
        shutdown_policy=policy,
        clock=FixedClock(),
        monotonic_clock=_RealClock(),
        active_work_controller=controller,
    )
    recorder = ShutdownPhaseRecorder(clock=executor.clock)
    budget = HostedApplicationGlobalShutdownBudget(
        deadline_monotonic=time.monotonic() + 3.0,
        monotonic_clock=_RealClock(),
    )
    started = time.monotonic()
    await asyncio.wait_for(executor.execute(request=None, budget=budget, recorder=recorder), timeout=_WAIT)
    elapsed = time.monotonic() - started
    snapshot = build_shutdown_execution_snapshot(
        shutdown_policy=policy,
        request=None,
        clock=executor.clock,
        recorder=recorder,
        active_work_before=0,
        active_work_after=controller.active_work_count(),
    )
    return snapshot, elapsed


async def _start_held(gate: InFlightExecutionAdapter, inner: _HeldAdapter, run_id: str) -> asyncio.Task:
    task = asyncio.create_task(gate.start_execution(_req(run_id)))
    assert await asyncio.to_thread(inner.entered.wait, _WAIT)
    return task


@pytest.mark.asyncio
async def test_drain_timeout_with_stuck_work_is_surfaced_and_work_is_not_dropped() -> None:
    inner = _HeldAdapter()
    gate = InFlightExecutionAdapter(inner)
    controller = BackgroundActiveWorkController([gate], cancel_grace_seconds=0.05)
    task = await _start_held(gate, inner, "stuck")
    policy = ShutdownPolicy.drain_then_cancel(drain_timeout_seconds=0.2, cancel_timeout_seconds=0.5)
    try:
        snapshot, elapsed = await _run_executor(policy, controller)
        assert elapsed < 2.5, "drain timeout must be bounded, not hang"
        assert snapshot.timed_out is True
        assert snapshot.forced is True
        drain = [r for r in snapshot.phase_records if r.phase is HostedApplicationShutdownPhase.DRAIN]
        assert [r.outcome for r in drain] == [HostedApplicationShutdownPhaseOutcome.TIMED_OUT]
        # Not silently dropped: the request is still counted and still running, never reported idle.
        assert snapshot.active_work_after == 1
        assert gate.in_flight_count() == 1
        assert inner.finished == []
        # Intake stayed closed through drain and cancel.
        with pytest.raises(QueueIntakeClosedError):
            await gate.start_execution(_req("late"))
        assert inner.started == ["stuck"]
    finally:
        inner.release.set()
        await task
    assert inner.finished == ["stuck"]
    assert gate.in_flight_count() == 0


@pytest.mark.asyncio
async def test_wait_until_complete_timeout_surfaces_instead_of_reporting_clean() -> None:
    inner = _HeldAdapter()
    gate = InFlightExecutionAdapter(inner)
    controller = BackgroundActiveWorkController([gate])
    task = await _start_held(gate, inner, "stuck")
    policy = ShutdownPolicy.wait_until_complete(drain_timeout_seconds=0.2)
    try:
        snapshot, elapsed = await _run_executor(policy, controller)
        assert elapsed < 2.5
        assert snapshot.timed_out is True
        assert snapshot.active_work_after == 1
        assert inner.finished == []
    finally:
        inner.release.set()
        await task


@pytest.mark.asyncio
async def test_drain_completes_clean_when_work_finishes_and_late_work_never_runs() -> None:
    inner = _HeldAdapter()
    gate = InFlightExecutionAdapter(inner)
    controller = BackgroundActiveWorkController([gate])
    task = await _start_held(gate, inner, "inflight")
    await controller.stop_intake()
    with pytest.raises(QueueIntakeClosedError):
        await gate.start_execution(_req("late"))
    waiter = asyncio.ensure_future(controller.wait_for_idle())
    await asyncio.sleep(0.2)
    assert not waiter.done(), "drain reported idle while a request was in flight"
    inner.release.set()
    await asyncio.wait_for(waiter, timeout=_WAIT)
    await task
    assert inner.finished == ["inflight"]
    assert inner.started == ["inflight"]
    assert controller.active_work_count() == 0


@pytest.mark.asyncio
async def test_cancel_active_work_is_bounded_keeps_intake_closed_and_keeps_stuck_work_counted() -> None:
    inner = _HeldAdapter()
    gate = InFlightExecutionAdapter(inner)
    controller = BackgroundActiveWorkController([gate], cancel_grace_seconds=0.1)
    task = await _start_held(gate, inner, "stuck")
    try:
        started = time.monotonic()
        await asyncio.wait_for(controller.cancel_active_work(), timeout=_WAIT)
        assert time.monotonic() - started < 2.5
        assert controller.active_work_count() == 1
        with pytest.raises(QueueIntakeClosedError):
            await gate.start_execution(_req("late"))
    finally:
        inner.release.set()
        await task
