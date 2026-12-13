# © Artur Czarnecki. All rights reserved.

"""F-3: the drain idle predicate must wait for an acquire in progress and for its pending terminal."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Coroutine, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import pytest
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionRequest,
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyOverloadMode,
    DependencyConcurrencyPermit,
    DependencyConcurrencyPolicy,
)
from intergrax.runtime.resilience import dependency_attempt_execution_boundary as boundary_module
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
    DependencyAttemptExecutionBoundaryClosedError,
)
from intergrax.runtime.resilience.local_dependency_concurrency_admission import LocalDependencyConcurrencyAdmission

pytestmark = [pytest.mark.unit]

_WAIT = 20.0
_KNOWN = DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value="f3.known")
_UNKNOWN = DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value="f3.unknown")


def _request(identity: DependencyConcurrencyIdentity) -> DependencyConcurrencyAdmissionRequest:
    return DependencyConcurrencyAdmissionRequest(dependency=identity, tenant_id=None)


def _boundary() -> DependencyAttemptExecutionBoundary:
    policy = DependencyConcurrencyPolicy(
        max_concurrent_calls=1,
        overload_mode=DependencyConcurrencyOverloadMode.REJECT,
        wait_timeout_seconds=None,
    )
    return DependencyAttemptExecutionBoundary(LocalDependencyConcurrencyAdmission({_KNOWN: policy}))


class _ObservedCondition:
    """Delegates to the real drain condition and reports every wait of the drain loop."""

    def __init__(self, real: threading.Condition, progress: threading.Event) -> None:
        self._real = real
        self._progress = progress

    def __enter__(self) -> object:
        return self._real.__enter__()

    def __exit__(self, *exc: object) -> object:
        return self._real.__exit__(*exc)

    def notify_all(self) -> None:
        self._real.notify_all()

    def wait(self, timeout: float | None = None) -> bool:
        self._progress.set()
        return self._real.wait(timeout)


class _DrainObserver:
    """Records whether the in-flight wait returned (next drain phase entered) or blocked."""

    def __init__(self, boundary: DependencyAttemptExecutionBoundary) -> None:
        self.progress = threading.Event()
        self.passed_in_flight_wait = threading.Event()
        boundary._drain_condition = _ObservedCondition(boundary._drain_condition, self.progress)  # type: ignore[assignment]  # noqa: SLF001
        original = boundary._wait_for_detached_releases  # noqa: SLF001

        def _next_phase() -> None:
            self.passed_in_flight_wait.set()
            self.progress.set()
            original()

        boundary._wait_for_detached_releases = _next_phase  # type: ignore[method-assign]  # noqa: SLF001


@contextmanager
def _owned(boundary: DependencyAttemptExecutionBoundary) -> Iterator[None]:
    try:
        yield
    finally:
        boundary.close()


def _start_drain(boundary: DependencyAttemptExecutionBoundary) -> tuple[threading.Thread, list[BaseException]]:
    errors: list[BaseException] = []

    def _run() -> None:
        try:
            boundary.drain_and_close()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=_run, name="f3-drain", daemon=True)
    thread.start()
    return thread, errors


def test_drain_waits_for_an_acquire_call_still_in_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    boundary = _boundary()
    stalled = threading.Event()
    resume = threading.Event()
    original = boundary_module._AcquirePermitHandoff.claim_successful_grant

    def _stall(self: object) -> bool:
        stalled.set()
        assert resume.wait(_WAIT)
        return original(self)  # type: ignore[arg-type]

    monkeypatch.setattr(boundary_module._AcquirePermitHandoff, "claim_successful_grant", _stall)
    outcomes: list[BaseException] = []

    def _acquire_known() -> None:
        try:
            boundary.acquire(_request(_KNOWN))
        except BaseException as exc:  # noqa: BLE001
            outcomes.append(exc)

    caller = threading.Thread(target=_acquire_known, daemon=True)
    drain: threading.Thread | None = None
    with _owned(boundary):
        try:
            caller.start()
            assert stalled.wait(_WAIT)
            # Everything but the active acquire call has settled: no in-flight handoff, no pending terminal.
            with boundary._drain_condition:  # noqa: SLF001
                assert boundary._drain_condition.wait_for(  # noqa: SLF001
                    lambda: (
                        boundary._pending_acquire_terminals == 0  # noqa: SLF001
                        and not boundary._in_flight_acquire_handoffs
                    ),  # noqa: SLF001
                    timeout=_WAIT,
                )
                assert boundary._active_acquire_calls == 1  # noqa: SLF001
            observer = _DrainObserver(boundary)
            drain, errors = _start_drain(boundary)
            assert observer.progress.wait(_WAIT)
            assert not observer.passed_in_flight_wait.is_set(), "drain went on while an acquire was in progress"
            assert drain.is_alive()
        finally:
            resume.set()
            caller.join(_WAIT)
        assert not caller.is_alive()
        # Shutdown won the race, so the late grant is refused and its permit released.
        assert len(outcomes) == 1
        assert isinstance(outcomes[0], DependencyAttemptExecutionBoundaryClosedError)
        assert drain is not None
        drain.join(_WAIT)
        assert not drain.is_alive()
        assert errors == []
        assert observer.passed_in_flight_wait.is_set()


class _GatedAdmission(LocalDependencyConcurrencyAdmission):
    """Holds the physical acquire until the test opens the gate, then applies the local policy."""

    __slots__ = ("entered", "gate")

    def __init__(self, policies: Mapping[DependencyConcurrencyIdentity, DependencyConcurrencyPolicy]) -> None:
        super().__init__(policies)
        self.entered = threading.Event()
        self.gate = threading.Event()

    async def acquire(self, request: DependencyConcurrencyAdmissionRequest) -> DependencyConcurrencyPermit:
        self.entered.set()
        await asyncio.get_running_loop().run_in_executor(None, self.gate.wait, _WAIT)
        return await super().acquire(request)


def test_drain_waits_for_a_pending_acquire_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = DependencyConcurrencyPolicy(
        max_concurrent_calls=1,
        overload_mode=DependencyConcurrencyOverloadMode.REJECT,
        wait_timeout_seconds=None,
    )
    admission = _GatedAdmission({_KNOWN: policy})
    boundary = DependencyAttemptExecutionBoundary(admission)
    callback_registered = threading.Event()
    real_run_coroutine_threadsafe = asyncio.run_coroutine_threadsafe

    def _run_and_report_registration(coro: Coroutine[Any, Any, Any], loop: asyncio.AbstractEventLoop) -> Any:
        future = real_run_coroutine_threadsafe(coro, loop)
        real_add = future.add_done_callback

        def _add(callback: Callable[[Any], object]) -> None:
            real_add(callback)
            callback_registered.set()

        future.add_done_callback = _add  # type: ignore[method-assign]
        return future

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", _run_and_report_registration)
    stalled = threading.Event()
    resume = threading.Event()
    original = boundary._unregister_in_flight_acquire_if_pre_start  # noqa: SLF001

    def _stall(in_flight_seq: int, handoff: object) -> None:
        stalled.set()
        assert resume.wait(_WAIT)
        original(in_flight_seq, handoff)  # type: ignore[arg-type]

    monkeypatch.setattr(boundary, "_unregister_in_flight_acquire_if_pre_start", _stall)
    failures: list[BaseException] = []

    def _acquire_unknown() -> None:
        try:
            boundary.acquire(_request(_UNKNOWN))
        except BaseException as exc:  # noqa: BLE001
            failures.append(exc)

    caller = threading.Thread(target=_acquire_unknown, daemon=True)
    drain: threading.Thread | None = None
    with _owned(boundary):
        try:
            caller.start()
            assert admission.entered.wait(_WAIT)
            # The terminal callback is registered before the acquire completes, so it runs on the loop thread.
            assert callback_registered.wait(_WAIT)
            admission.gate.set()
            assert stalled.wait(_WAIT)
            caller.join(_WAIT)
            assert not caller.is_alive()
            assert len(failures) == 1  # acquire() returned (policy missing); only the terminal callback is pending
            with boundary._drain_condition:  # noqa: SLF001
                assert boundary._drain_condition.wait_for(  # noqa: SLF001
                    lambda: not boundary._in_flight_acquire_handoffs,  # noqa: SLF001
                    timeout=_WAIT,
                )
                assert boundary._active_acquire_calls == 0  # noqa: SLF001
                assert boundary._pending_acquire_terminals == 1  # noqa: SLF001
            observer = _DrainObserver(boundary)
            drain, errors = _start_drain(boundary)
            assert observer.progress.wait(_WAIT)
            assert not observer.passed_in_flight_wait.is_set(), "drain went on while an acquire terminal was pending"
            assert drain.is_alive()
        finally:
            admission.gate.set()
            resume.set()
        assert drain is not None
        drain.join(_WAIT)
        assert not drain.is_alive()
        assert errors == []
        assert observer.passed_in_flight_wait.is_set()
