# © Artur Czarnecki. All rights reserved.

"""Active-work source and controller wiring for the Tier-3 queue worker (WL-K1-A-07, Q-RC-03).

``InFlightExecutionAdapter`` wraps the host's execution adapter: it counts dispatches that are in
progress, and after ``stop_intake`` it refuses new ones. It satisfies ``ActiveWorkSource``, so the
Tier-0 ``BackgroundActiveWorkController`` can drain it at hosted shutdown. With an out-of-process
worker the handler runs in the worker process; this source then covers only the dispatch (and, with
``wait_for_result``, the wait) in the API process, and says so by counting nothing more.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence

from intergrax.background_tasks.active_work import ActiveWorkSource, BackgroundActiveWorkController
from intergrax.fastapi_core.execution.adapters.adapter import ExecutionAdapter
from intergrax.fastapi_core.execution.models import ExecutionRequest
from intergrax.utils.attribute_access import optional

__all__ = [
    "QUEUE_ACTIVE_WORK_SOURCES_STATE_KEY",
    "DeferredAppActiveWorkController",
    "InFlightExecutionAdapter",
    "QueueIntakeClosedError",
    "active_work_controller_for_sources",
]

QUEUE_ACTIVE_WORK_SOURCES_STATE_KEY = "queue_active_work_sources"


class QueueIntakeClosedError(RuntimeError):
    """Raised for an execution dispatched after the host closed queue intake for shutdown."""


class InFlightExecutionAdapter:
    """ExecutionAdapter decorator that is also an ``ActiveWorkSource``."""

    def __init__(self, inner: ExecutionAdapter, *, release: Sequence[Callable[[], object]] = ()) -> None:
        self._inner = inner
        self._release = tuple(release)
        self._released = False
        self._intake_open = True
        self._in_flight = 0
        self._idle = threading.Condition()

    @property
    def inner(self) -> ExecutionAdapter:
        return self._inner

    async def start_execution(self, request: ExecutionRequest) -> None:
        with self._idle:
            if not self._intake_open:
                raise QueueIntakeClosedError("queue intake is closed for shutdown")
            self._in_flight += 1
        try:
            await self._inner.start_execution(request)
        finally:
            with self._idle:
                self._in_flight -= 1
                self._idle.notify_all()

    def shutdown(self, wait: bool = True) -> None:
        self._inner.shutdown(wait)
        with self._idle:
            if self._released:
                return
            self._released = True
        # Worker-side clients this attempt opened (ledger, checkpoint store, Celery app) are released
        # once with the adapter, so a hosted restart does not leak the previous attempt's clients.
        for release in self._release:
            try:
                release()
            except Exception:  # noqa: BLE001, S110 - shutdown must not raise
                pass

    def stop_intake(self) -> None:
        with self._idle:
            self._intake_open = False

    def in_flight_count(self) -> int:
        with self._idle:
            return self._in_flight

    def wait_idle(self, timeout_seconds: float) -> bool:
        with self._idle:
            return self._idle.wait_for(lambda: self._in_flight == 0, timeout=timeout_seconds)


def active_work_controller_for_sources(
    sources: Sequence[ActiveWorkSource],
    *,
    cancel_grace_seconds: float = 1.0,
) -> BackgroundActiveWorkController | None:
    """The product drain controller for the given sources; ``None`` when the host has none."""
    if not sources:
        return None
    return BackgroundActiveWorkController(sources, cancel_grace_seconds=cancel_grace_seconds)


class DeferredAppActiveWorkController:
    """Hosted-shutdown controller that resolves the queue sources from the built app at call time.

    The hosted runner asks for its controller before the ASGI app exists (the app is built when the
    runtime starts, and again on a restart), so the sources are read lazily from
    ``app.state.queue_active_work_sources``. With no app or no sources it is idle.
    """

    def __init__(self, app_getter: Callable[[], object | None], *, cancel_grace_seconds: float = 1.0) -> None:
        self._app_getter = app_getter
        self._cancel_grace_seconds = cancel_grace_seconds

    def _controller(self) -> BackgroundActiveWorkController | None:
        app = self._app_getter()
        state = optional(app, "state", None)
        sources = optional(state, QUEUE_ACTIVE_WORK_SOURCES_STATE_KEY, ())
        return active_work_controller_for_sources(sources, cancel_grace_seconds=self._cancel_grace_seconds)

    async def stop_intake(self) -> None:
        controller = self._controller()
        if controller is not None:
            await controller.stop_intake()

    def active_work_count(self) -> int:
        controller = self._controller()
        return controller.active_work_count() if controller is not None else 0

    async def wait_for_idle(self) -> None:
        controller = self._controller()
        if controller is not None:
            await controller.wait_for_idle()

    async def cancel_active_work(self) -> None:
        controller = self._controller()
        if controller is not None:
            await controller.cancel_active_work()
