# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""In-flight counting ``ExecutionAdapter`` decorator (WL-K1-A-07, Q-RC-03).

``InFlightExecutionAdapter`` wraps the host's execution adapter: it counts dispatches that are in
progress, and after ``stop_intake`` it refuses new ones. It satisfies ``ActiveWorkSource``, so the
Tier-0 ``BackgroundActiveWorkController`` can drain it at hosted shutdown. With an out-of-process
worker the handler runs in the worker process; this source then covers only the dispatch (and, with
``wait_for_result``, the wait) in the API process, and says so by counting nothing more.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence

from intergrax.fastapi_core.execution.adapters.adapter import ExecutionAdapter
from intergrax.fastapi_core.execution.models import ExecutionRequest

__all__ = ["InFlightExecutionAdapter", "QueueIntakeClosedError"]

logger = logging.getLogger(__name__)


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
        try:
            self._inner.shutdown(wait)
        finally:
            # Release runs even when the inner shutdown raises; that exception still reaches the caller.
            self._release_once()

    def _release_once(self) -> None:
        with self._idle:
            if self._released:
                return
            self._released = True
        # Worker-side clients this attempt opened (ledger, checkpoint store, Celery app) are released
        # once with the adapter, so a hosted restart does not leak the previous attempt's clients.
        for release in self._release:
            try:
                release()
            except Exception:  # noqa: BLE001 - shutdown must not raise from a release callback
                logger.warning("in_flight_adapter_release_callback_failed", exc_info=True)

    def stop_intake(self) -> None:
        with self._idle:
            self._intake_open = False

    def in_flight_count(self) -> int:
        with self._idle:
            return self._in_flight

    def wait_idle(self, timeout_seconds: float) -> bool:
        with self._idle:
            return self._idle.wait_for(lambda: self._in_flight == 0, timeout=timeout_seconds)
