# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P21: in-flight set safety (NV-4-D1) and pins for the swap/close/timeout interleavings.

MC: the in-flight add happens under the same lock as the swap's pending check.
MG: a never-started attempt cancelled on timeout settles its boundary record at once.
ML: a close that times out cancels queued (never started) attempts.
Every interleaving is driven by events; the only timed waits are bounded negative confirmations.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import pytest
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.tools.invoker import (
    RuntimeToolInvokerShutdownTimeoutError,
)
from tests.unit.runtime.nexus.tools.test_tool_life_x_independent_review_defects import (
    _boundary,
    _contract,
    _GatedExecutor,
    _invoker,
    _request,
)
from tests.unit.runtime.tools.test_tools_side_effect_safety import (
    ValueOutput,
    _side_effect_safety_governed_scope,
    _state_with_enforce_allow,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_JOIN_SECONDS = 15.0
_NEGATIVE_WAIT_SECONDS = 0.3


class _PerValueExecutor:
    """Each call blocks until the event of its value is set; effects are recorded."""

    def __init__(self, *values: int) -> None:
        self.gates = {value: threading.Event() for value in values}
        self.started = {value: threading.Event() for value in values}
        self.effects: list[int] = []

    def execute(self, request: Any) -> ValueOutput:
        value = request.input.value
        self.started[value].set()
        assert self.gates[value].wait(timeout=30.0)
        self.effects.append(value)
        return ValueOutput(result=value)

    def release_all(self) -> None:
        for gate in self.gates.values():
            gate.set()


@pytest.fixture
def cleanup() -> Iterator[list[Any]]:
    """Callables run at teardown so a failing test never leaves a worker blocked."""
    actions: list[Any] = []
    yield actions
    for action in reversed(actions):
        try:
            action()
        except BaseException:  # noqa: BLE001, S110
            pass


# --------------------------------------------------------------------------------------------
# NV-4-D1: a done-callback discard concurrent with the swap's iteration of the in-flight set.
# --------------------------------------------------------------------------------------------


class _HookedSet(set):  # type: ignore[type-arg]
    """Pauses iteration after its first item until a concurrent discard completed (or a bound)."""

    def __init__(self) -> None:
        super().__init__()
        self.iterating = threading.Event()
        self.discard_done = threading.Event()

    def discard(self, element: Any) -> None:
        super().discard(element)
        self.discard_done.set()

    def __iter__(self) -> Iterator[Any]:
        inner = super().__iter__()
        first = True
        for item in inner:
            yield item
            if first:
                first = False
                self.iterating.set()
                self.discard_done.wait(timeout=_NEGATIVE_WAIT_SECONDS)


def test_d1_done_callback_discard_during_swap_iteration_does_not_fail_the_swap(
    cleanup: list[Any],
) -> None:
    executor = _PerValueExecutor(10, 11)
    invoker = _invoker(executor, contract=_contract(timeout_ms=30_000))
    cleanup.append(invoker.close)
    cleanup.append(executor.release_all)
    hooked = _HookedSet()
    invoker._inflight_attempts = hooked  # noqa: SLF001
    first = invoker._submit_physical_attempt(_request(10), timeout_s=30.0)  # noqa: SLF001
    second = invoker._submit_physical_attempt(_request(11), timeout_s=30.0)  # noqa: SLF001
    assert executor.started[10].wait(timeout=_JOIN_SECONDS)
    assert executor.started[11].wait(timeout=_JOIN_SECONDS)

    outcome: list[BaseException | None] = []

    def _swap() -> None:
        try:
            invoker._drain_and_retire_for_swap()  # noqa: SLF001
            outcome.append(None)
        except BaseException as exc:  # noqa: BLE001
            outcome.append(exc)

    swapper = threading.Thread(target=_swap)
    swapper.start()
    assert hooked.iterating.wait(timeout=_JOIN_SECONDS)
    executor.gates[10].set()  # the worker's done-callback now races the swap's iteration
    assert first.result(timeout=_JOIN_SECONDS).result == 10
    executor.gates[11].set()
    assert second.result(timeout=_JOIN_SECONDS).result == 11
    swapper.join(timeout=_JOIN_SECONDS)

    assert not swapper.is_alive()
    assert outcome == [None]
    assert invoker._execution_pool_closed is True  # noqa: SLF001


# --------------------------------------------------------------------------------------------
# MC: the in-flight add and the swap's pending check are one atomic step under the lock.
# --------------------------------------------------------------------------------------------


class _ObservedLock:
    """Lock wrapper that reports when a named thread tries to take it and when it leaves."""

    def __init__(self, watched_thread_name: str) -> None:
        self._lock = threading.Lock()
        self._watched = watched_thread_name
        self.watched_attempting = threading.Event()
        self.watched_left = threading.Event()
        self.admission_stopped_when_watched_left: bool | None = None
        self.owner: Any = None

    def __enter__(self) -> bool:
        if threading.current_thread().name == self._watched:
            self.watched_attempting.set()
        return self._lock.acquire()

    def __exit__(self, *exc_info: object) -> None:
        if threading.current_thread().name == self._watched and not self.watched_left.is_set():
            self.admission_stopped_when_watched_left = self.owner._admission_stopped  # noqa: SLF001
            self.watched_left.set()
        self._lock.release()


def test_mc_attempt_is_registered_before_the_swap_may_judge_the_set_empty(cleanup: list[Any]) -> None:
    executor = _PerValueExecutor(10)
    invoker = _invoker(executor, contract=_contract(timeout_ms=30_000))
    cleanup.append(invoker.close)
    cleanup.append(executor.release_all)
    lock = _ObservedLock("p21-swapper")
    lock.owner = invoker
    invoker._inflight_lock = lock  # noqa: SLF001
    real_submit = invoker._execution_pool.submit  # noqa: SLF001
    submitted = threading.Event()

    def _submit(fn: Any, *args: Any) -> Future[Any]:
        future = real_submit(fn, *args)
        submitted.set()
        # Hold the submitter between "pool accepted" and "registered in flight" until the swap
        # has tried to take the lock; if the swap is not blocked by the lock it finishes its
        # check inside this window.
        assert lock.watched_attempting.wait(timeout=_JOIN_SECONDS)
        lock.watched_left.wait(timeout=_NEGATIVE_WAIT_SECONDS)
        return future

    invoker._execution_pool.submit = _submit  # type: ignore[method-assign]  # noqa: SLF001
    holder: list[Future[Any]] = []
    submitter = threading.Thread(
        target=lambda: holder.append(invoker._submit_physical_attempt(_request(10), timeout_s=30.0)),  # noqa: SLF001
    )
    outcome: list[BaseException | None] = []

    def _swap() -> None:
        try:
            invoker._drain_and_retire_for_swap()  # noqa: SLF001
            outcome.append(None)
        except BaseException as exc:  # noqa: BLE001
            outcome.append(exc)

    swapper = threading.Thread(target=_swap, name="p21-swapper")
    submitter.start()
    assert submitted.wait(timeout=_JOIN_SECONDS)
    swapper.start()
    assert lock.watched_left.wait(timeout=_JOIN_SECONDS)
    # Its first look at the set happened while the attempt was accepted: it must have seen it.
    assert lock.admission_stopped_when_watched_left is False
    executor.gates[10].set()
    submitter.join(timeout=_JOIN_SECONDS)
    swapper.join(timeout=_JOIN_SECONDS)
    assert not submitter.is_alive()
    assert not swapper.is_alive()
    assert outcome == [None]
    assert executor.effects == [10]


# --------------------------------------------------------------------------------------------
# MG: timed-out never-started attempt is cancelled and its boundary record settled at once.
# --------------------------------------------------------------------------------------------


def test_mg_timed_out_queued_attempt_is_cancelled_and_settles_its_boundary_record(cleanup: list[Any]) -> None:
    executor = _GatedExecutor()
    boundary = _boundary()
    invoker = _invoker(executor, contract=_contract(timeout_ms=150), boundary=boundary)
    cleanup.append(invoker.close)
    cleanup.append(executor.release.set)
    invoker._execution_pool.shutdown(wait=True)  # noqa: SLF001
    invoker._execution_pool = ThreadPoolExecutor(max_workers=1)  # noqa: SLF001
    state = _state_with_enforce_allow()
    with _side_effect_safety_governed_scope():
        blocked = invoker.invoke(state=state, agent_id="agent", request=_request(1))
        assert executor.started.is_set()
        queued = invoker.invoke(state=state, agent_id="agent", request=_request(2))

    assert blocked.error is not None
    assert queued.error is not None
    assert queued.error.error_code == RuntimeErrorCode.TIMEOUT
    # The worker is still blocked on request 1 (running, detached, holds its record). Request 2
    # never started: only the cancel settles its record before the worker is released.
    assert len(boundary._attempts) == 1  # noqa: SLF001
    assert len(boundary._detached_pending_release) == 1  # noqa: SLF001
    executor.release.set()


# --------------------------------------------------------------------------------------------
# ML: a close that times out cancels queued attempts (they never run afterwards).
# --------------------------------------------------------------------------------------------


def test_ml_close_timeout_cancels_queued_attempts(cleanup: list[Any]) -> None:
    executor = _PerValueExecutor(10, 11)
    invoker = _invoker(executor, contract=_contract(timeout_ms=30_000))
    cleanup.append(executor.release_all)
    cleanup.append(lambda: invoker.close())
    invoker._close_drain_timeout_seconds = 0.2  # noqa: SLF001
    invoker._execution_pool.shutdown(wait=True)  # noqa: SLF001
    invoker._execution_pool = ThreadPoolExecutor(max_workers=1)  # noqa: SLF001
    running = invoker._submit_physical_attempt(_request(10), timeout_s=30.0)  # noqa: SLF001
    assert executor.started[10].wait(timeout=_JOIN_SECONDS)
    queued = invoker._submit_physical_attempt(_request(11), timeout_s=30.0)  # noqa: SLF001

    with pytest.raises(RuntimeToolInvokerShutdownTimeoutError):
        invoker.close()

    assert queued.cancelled() is True
    executor.release_all()
    assert running.result(timeout=_JOIN_SECONDS).result == 10
    invoker.close()
    assert executor.effects == [10]
    assert executor.started[11].is_set() is False
