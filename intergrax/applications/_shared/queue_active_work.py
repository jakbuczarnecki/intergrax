# © Artur Czarnecki. All rights reserved.

"""Active-work source and controller wiring for the Tier-3 queue worker (WL-K1-A-07, Q-RC-03).

``InFlightExecutionAdapter`` wraps the host's execution adapter: it counts dispatches that are in
progress, and after ``stop_intake`` it refuses new ones. It satisfies ``ActiveWorkSource``, so the
Tier-0 ``BackgroundActiveWorkController`` can drain it at hosted shutdown. With an out-of-process
worker the handler runs in the worker process; this source then covers only the dispatch (and, with
``wait_for_result``, the wait) in the API process, and says so by counting nothing more.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from intergrax.background_tasks.active_work import ActiveWorkSource, BackgroundActiveWorkController
from intergrax.fastapi_core.execution.adapters.in_flight_adapter import (
    InFlightExecutionAdapter,
    QueueIntakeClosedError,
)
from intergrax.utils.attribute_access import optional

__all__ = [
    "QUEUE_ACTIVE_WORK_SOURCES_STATE_KEY",
    "DeferredAppActiveWorkController",
    "InFlightExecutionAdapter",
    "QueueIntakeClosedError",
    "active_work_controller_for_sources",
]

QUEUE_ACTIVE_WORK_SOURCES_STATE_KEY = "queue_active_work_sources"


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
