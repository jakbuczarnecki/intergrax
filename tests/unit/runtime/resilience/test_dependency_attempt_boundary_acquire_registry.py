# © Artur Czarnecki. All rights reserved.

"""The boundary keeps no acquire registry entry once an acquire has ended."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from concurrent.futures import Future, wait

import intergrax.runtime.resilience.dependency_attempt_execution_boundary as dab_module
import pytest
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionRequest,
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
)
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
    DependencyAttemptExecutionBoundaryClosedError,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _Permit:
    def __init__(self, admission: _Admission) -> None:
        self._admission = admission

    async def release(self) -> None:
        self._admission.active -= 1
        self._admission.released += 1


class _Admission:
    def __init__(self) -> None:
        self.active = 0
        self.released = 0

    async def acquire(self, request: DependencyConcurrencyAdmissionRequest) -> _Permit:
        self.active += 1
        return _Permit(self)


def _request() -> DependencyConcurrencyAdmissionRequest:
    return DependencyConcurrencyAdmissionRequest(
        dependency=DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value="probe"),
        tenant_id="tenant-a",
    )


def _assert_no_registry_entry(boundary: DependencyAttemptExecutionBoundary) -> None:
    assert len(boundary._in_flight_acquire_futures) == 0
    assert len(boundary._in_flight_acquire_handoffs) == 0
    assert len(boundary._pending_acquire_futures) == 0
    assert len(boundary._pending_async_release_futures) == 0
    assert len(boundary._attempts) == 0
    assert boundary._pending_acquire_terminals == 0
    assert boundary._active_acquire_calls == 0


def _finish_before_returning(
    monkeypatch: pytest.MonkeyPatch,
    *,
    then: list[DependencyAttemptExecutionBoundary] | None = None,
) -> None:
    """Make the acquire coroutine end before the caller receives its future."""
    submit = asyncio.run_coroutine_threadsafe

    def _submit(coro: Coroutine[object, object, object], loop: asyncio.AbstractEventLoop) -> Future[object]:
        future = submit(coro, loop)
        if coro.__name__ == "_acquire_coro":
            assert wait([future], timeout=10.0).done
            for boundary in then or []:
                boundary.begin_shutdown()
        return future

    monkeypatch.setattr(dab_module.asyncio, "run_coroutine_threadsafe", _submit)


def test_acquire_finished_before_registration_leaves_no_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    admission = _Admission()
    boundary = DependencyAttemptExecutionBoundary(admission)
    _finish_before_returning(monkeypatch)
    try:
        boundary.complete_direct(boundary.acquire(_request()))
    finally:
        boundary.close()
    _assert_no_registry_entry(boundary)
    assert (admission.active, admission.released) == (0, 1)


def test_repeated_acquires_leave_no_entry() -> None:
    admission = _Admission()
    boundary = DependencyAttemptExecutionBoundary(admission)
    try:
        for _ in range(500):
            boundary.complete_direct(boundary.acquire(_request()))
    finally:
        boundary.close()
    _assert_no_registry_entry(boundary)
    assert (admission.active, admission.released) == (0, 500)


def test_shutdown_between_finished_acquire_and_registration_releases_the_permit_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admission = _Admission()
    boundary = DependencyAttemptExecutionBoundary(admission)
    _finish_before_returning(monkeypatch, then=[boundary])
    try:
        with pytest.raises(DependencyAttemptExecutionBoundaryClosedError):
            boundary.acquire(_request())
    finally:
        boundary.drain_and_close()
    _assert_no_registry_entry(boundary)
    assert (admission.active, admission.released) == (0, 1)
