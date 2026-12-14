# © Artur Czarnecki. All rights reserved.
"""ECS-S5-42-P39: an interrupted wait on a still running tool thread records UNKNOWN, never FAILED.

``RuntimeToolInvoker._execute_once`` waits on ``future.result(timeout=...)``. When that wait is broken by something
that is not the tool's own outcome (``asyncio.CancelledError``, ``KeyboardInterrupt``) while the worker thread still
runs, the outcome is unknown: the effect may still happen. A timeout of the same wait records ``UNKNOWN`` with intent
``TERMINATING``; the interrupted wait used to record ``FAILED``, which claims a known outcome and which a later attempt
(``assert_may_begin_physical_attempt``) does not block. With a dependency boundary the interrupted wait also called
``complete_attached`` on an unfinished worker, which raises an invariant error that replaced the interruption and left
the concurrency permit attached for ever.

The deciding fact is whether the worker future has settled, not the exception type. Events and injected futures only:
no sleeps, no timing dependence.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from concurrent.futures import Future as ConcurrentFuture
from typing import Any

import pytest
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionRequest,
    DependencyConcurrencyAdmissionTimeoutError,
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyOverloadMode,
    DependencyConcurrencyPolicy,
)
from intergrax.contracts.external_operation_cancellation import (
    ExternalOperationIntentState,
    ExternalOperationPhysicalState,
)
from intergrax.runtime.cancellation.coordinator import CANCELLATION_REQUESTED_KEY
from intergrax.runtime.external_operations.external_operation_ownership import (
    ExternalOperationStartSuppressedError,
    ProcessLocalExternalOperationOwner,
)
from intergrax.runtime.external_operations.external_operation_state_store import (
    InMemoryExternalOperationStateStore,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
)
from intergrax.runtime.resilience.local_dependency_concurrency_admission import (
    LocalDependencyConcurrencyAdmission,
)
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from intergrax.utils import attribute_access
from pydantic import BaseModel
from testing_support.builder import canonical_governed_execution_scope, canonical_run_id_for_tests

# Loading the side-effect-safety helper module first avoids a circular import (see the C0 module).
from tests.unit.runtime.tools import test_tools_side_effect_safety as _helpers  # noqa: F401

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_RUN_ID = canonical_run_id_for_tests("ecs-s5-42-p39")
_TOOL_ID = "p39.interrupted"
_SAFETY_WAIT_S = 30.0
_PHYS = ExternalOperationPhysicalState
_INTERRUPTIONS = [asyncio.CancelledError, KeyboardInterrupt]


class _In(BaseModel):
    value: int


class _Out(BaseModel):
    value: int


class _State:
    tenant_id = "tenant-p39"
    run_id = _RUN_ID
    task_id = None

    def __init__(self) -> None:
        self.metadata: dict[str, object] = {}
        self.request = type("Req", (), {"metadata": self.metadata})()


class _Tool:
    """Executor: the first call blocks on ``release`` (or raises ``fail_with``); later calls return at once.

    A later call therefore never hangs a test: on a defect it shows up as ``calls`` above 1.
    """

    def __init__(self, release: threading.Event, *, fail_with: BaseException | None = None) -> None:
        self.release = release
        self.fail_with = fail_with
        self._lock = threading.Lock()
        self.calls = 0
        self.in_flight = 0
        self.entered = threading.Event()
        self.finished = threading.Event()

    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        with self._lock:
            self.calls += 1
            first = self.calls == 1
        if self.fail_with is not None:
            raise self.fail_with
        if not first:
            return _Out(value=request.input.value)
        with self._lock:
            self.in_flight += 1
        self.entered.set()
        try:
            if not self.release.wait(_SAFETY_WAIT_S):
                raise TimeoutError("test teardown did not release the tool thread")
            return _Out(value=request.input.value)
        finally:
            with self._lock:
                self.in_flight -= 1
            self.finished.set()


class _InterruptedWait:
    """The caller's wait on a real or injected worker future is broken; everything else is the real future."""

    def __init__(self, real: Any, raised: BaseException) -> None:
        self._real = real
        self._raised = raised

    def result(self, timeout: float | None = None) -> object:
        del timeout
        raise self._raised

    def __getattr__(self, name: str) -> Any:
        return attribute_access.optional(self._real, name)


def _contract() -> ToolContract:
    return ToolContract(
        tool_id=_TOOL_ID,
        name="p39",
        description="",
        input_schema=_In,
        output_schema=_Out,
        error_mapping={},
        side_effects=True,
    )


def _request() -> ToolExecutionRequest[_In]:
    return ToolExecutionRequest(run_id=_RUN_ID, step_id="1", tool_id=_TOOL_ID, input=_In(value=1))


def _boundary() -> DependencyAttemptExecutionBoundary:
    identity = DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value=_TOOL_ID)
    return DependencyAttemptExecutionBoundary(
        LocalDependencyConcurrencyAdmission(
            {
                identity: DependencyConcurrencyPolicy(
                    max_concurrent_calls=1,
                    overload_mode=DependencyConcurrencyOverloadMode.WAIT_WITH_TIMEOUT,
                    wait_timeout_seconds=_SAFETY_WAIT_S,
                ),
            }
        )
    )


def _admission_request() -> DependencyConcurrencyAdmissionRequest:
    return DependencyConcurrencyAdmissionRequest(
        dependency=DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value=_TOOL_ID),
        tenant_id=_State.tenant_id,
    )


@pytest.fixture(autouse=True)
def _scope() -> Iterator[None]:
    with canonical_governed_execution_scope(_RUN_ID):
        yield


class _Rig:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, boundary: bool, tool: _Tool | None = None) -> None:
        self.release = threading.Event()
        self.tool = tool or _Tool(self.release)
        self.store = InMemoryExternalOperationStateStore()
        self.boundary = _boundary() if boundary else None
        self.contract = _contract()
        registry = ToolRegistry()
        registry.register(self.contract, object())
        self.invoker = RuntimeToolInvoker(
            registry=registry,
            executor=self.tool,
            external_operation_store=self.store,
            external_operation_owner=ProcessLocalExternalOperationOwner.mint(),
            dependency_attempt_boundary=self.boundary,
        )
        monkeypatch.setattr(self.invoker, "_require_current_attempt_authorization", lambda **_: None)
        self._monkeypatch = monkeypatch

    def interrupt_the_wait(self, raised: BaseException, *, injected: ConcurrentFuture[Any] | None = None) -> None:
        """Break the caller's wait; on the real worker future, or on an injected one that no thread serves."""
        original = self.invoker._submit_physical_attempt  # noqa: SLF001

        def _submit(request: object, *, timeout_s: float) -> _InterruptedWait:
            real = injected if injected is not None else original(request, timeout_s=timeout_s)  # type: ignore[arg-type]
            return _InterruptedWait(real, raised)

        self._monkeypatch.setattr(self.invoker, "_submit_physical_attempt", _submit)

    def stop_interrupting(self) -> None:
        """Later calls wait for real: a defect then shows as an executed call, never as an escaping interrupt."""
        self._monkeypatch.undo()
        self._monkeypatch = pytest.MonkeyPatch()
        self._monkeypatch.setattr(self.invoker, "_require_current_attempt_authorization", lambda **_: None)

    def run(self, state: _State | None = None) -> object:
        return self.invoker._execute_once(  # noqa: SLF001
            state or _State(),  # type: ignore[arg-type]
            "agent",
            self.contract,
            _request(),
        )

    def record(self) -> Any:
        records = list(self.store._records.values())  # noqa: SLF001
        assert len(records) == 1
        return records[0]

    def teardown(self) -> None:
        self.release.set()
        self.invoker.close()
        if self.boundary is not None:
            self.boundary.close()


@pytest.fixture(params=[False, True], ids=["no_boundary", "dependency_boundary"])
def with_boundary(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


@pytest.fixture
def make_rig(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    rigs: list[_Rig] = []

    def _make(*, boundary: bool, tool: _Tool | None = None) -> _Rig:
        rig = _Rig(monkeypatch, boundary=boundary, tool=tool)
        rigs.append(rig)
        return rig

    try:
        yield _make
    finally:
        for rig in rigs:
            rig.teardown()


# --------------------------------------------------------------------------- the defect


@pytest.mark.parametrize("interruption", _INTERRUPTIONS)
def test_interrupted_wait_on_a_live_thread_records_unknown_and_the_original_exception_propagates(
    make_rig: Any, with_boundary: bool, interruption: type[BaseException]
) -> None:
    rig = make_rig(boundary=with_boundary)
    raised = interruption()
    rig.interrupt_the_wait(raised)

    with pytest.raises(interruption) as excinfo:
        rig.run()

    assert excinfo.value is raised
    assert rig.tool.entered.wait(_SAFETY_WAIT_S) and rig.tool.in_flight == 1
    record = rig.record()
    assert record.physical_state is _PHYS.UNKNOWN
    assert record.intent_state is ExternalOperationIntentState.TERMINATING


@pytest.mark.parametrize("interruption", _INTERRUPTIONS)
def test_late_completion_changes_nothing_and_a_second_call_executes_nothing(
    make_rig: Any, with_boundary: bool, interruption: type[BaseException]
) -> None:
    rig = make_rig(boundary=with_boundary)
    rig.interrupt_the_wait(interruption())
    with pytest.raises(interruption):
        rig.run()
    assert rig.tool.entered.wait(_SAFETY_WAIT_S)
    snapshot = rig.record()
    rig.stop_interrupting()

    # A second call over the same durable operation is refused before it submits anything.
    with pytest.raises(ExternalOperationStartSuppressedError):
        rig.run()
    assert rig.tool.calls == 1

    rig.release.set()
    assert rig.tool.finished.wait(_SAFETY_WAIT_S)
    assert rig.tool.calls == 1 and rig.tool.in_flight == 0
    assert rig.record() == snapshot
    with pytest.raises(ExternalOperationStartSuppressedError):
        rig.run()
    assert rig.tool.calls == 1


@pytest.mark.parametrize("interruption", _INTERRUPTIONS)
def test_the_permit_is_held_until_the_worker_returns(make_rig: Any, interruption: type[BaseException]) -> None:
    rig = make_rig(boundary=True)
    raised = interruption()
    rig.interrupt_the_wait(raised)
    boundary = rig.boundary
    assert boundary is not None

    with pytest.raises(interruption) as excinfo:
        rig.run()
    # The interruption itself surfaces, not an invariant error of the boundary.
    assert excinfo.value is raised
    assert rig.tool.entered.wait(_SAFETY_WAIT_S) and rig.tool.in_flight == 1

    # The worker still runs: its permit is not available to another attempt (limit 1).
    with pytest.raises(DependencyConcurrencyAdmissionTimeoutError):
        boundary.acquire(_admission_request(), acquire_timeout_seconds=0.05)

    # Once the worker returns, the permit is released and a waiting attempt gets it.
    rig.release.set()
    handle = boundary.acquire(_admission_request(), acquire_timeout_seconds=_SAFETY_WAIT_S)
    boundary.complete_direct(handle)


# --------------------------------------------------------------------------- the worker future decides, not the type


def test_a_tools_own_exception_keeps_its_classification(make_rig: Any, with_boundary: bool) -> None:
    release = threading.Event()
    for failure, expected in (
        (RuntimeError("plain tool failure"), _PHYS.FAILED),
        (RuntimeError("http_transport_error: connection reset"), _PHYS.UNKNOWN),
    ):
        rig = make_rig(boundary=with_boundary, tool=_Tool(release, fail_with=failure))
        with pytest.raises(RuntimeError) as excinfo:
            rig.run()
        assert excinfo.value is failure
        assert rig.record().physical_state is expected


@pytest.mark.parametrize("interruption", _INTERRUPTIONS)
def test_a_wait_broken_while_the_future_settles_with_the_tools_exception_keeps_the_tools_classification(
    make_rig: Any, with_boundary: bool, interruption: type[BaseException]
) -> None:
    for failure, expected in (
        (RuntimeError("plain tool failure"), _PHYS.FAILED),
        (RuntimeError("http_transport_error: connection reset"), _PHYS.UNKNOWN),
    ):
        rig = make_rig(boundary=with_boundary)
        settled: ConcurrentFuture[Any] = ConcurrentFuture()
        assert settled.set_running_or_notify_cancel()
        settled.set_exception(failure)
        raised = interruption()
        rig.interrupt_the_wait(raised, injected=settled)
        with pytest.raises(interruption) as excinfo:
            rig.run()
        assert excinfo.value is raised
        assert rig.record().physical_state is expected
        assert rig.tool.calls == 0


@pytest.mark.parametrize("interruption", _INTERRUPTIONS)
def test_a_wait_broken_while_the_future_settles_successfully_records_succeeded(
    make_rig: Any, with_boundary: bool, interruption: type[BaseException]
) -> None:
    rig = make_rig(boundary=with_boundary)
    settled: ConcurrentFuture[Any] = ConcurrentFuture()
    assert settled.set_running_or_notify_cancel()
    settled.set_result(_Out(value=1))
    raised = interruption()
    rig.interrupt_the_wait(raised, injected=settled)

    with pytest.raises(interruption) as excinfo:
        rig.run()

    assert excinfo.value is raised
    assert rig.record().physical_state is _PHYS.SUCCEEDED
    if rig.boundary is not None:
        rig.boundary.complete_direct(rig.boundary.acquire(_admission_request(), acquire_timeout_seconds=_SAFETY_WAIT_S))


@pytest.mark.parametrize("interruption", _INTERRUPTIONS)
def test_a_queued_attempt_that_never_started_is_cancelled_like_on_a_timeout_and_recorded_unknown(
    make_rig: Any, with_boundary: bool, interruption: type[BaseException]
) -> None:
    rig = make_rig(boundary=with_boundary)
    queued: ConcurrentFuture[Any] = ConcurrentFuture()
    raised = interruption()
    rig.interrupt_the_wait(raised, injected=queued)

    with pytest.raises(interruption) as excinfo:
        rig.run()

    assert excinfo.value is raised
    assert queued.cancelled()
    assert rig.tool.calls == 0
    assert rig.record().physical_state is _PHYS.UNKNOWN
    if rig.boundary is not None:
        # Nothing runs for it: the permit went back at once.
        rig.boundary.complete_direct(rig.boundary.acquire(_admission_request(), acquire_timeout_seconds=_SAFETY_WAIT_S))


# --------------------------------------------------------------------------- S1: cooperative cancellation


@pytest.mark.parametrize("interruption", _INTERRUPTIONS)
def test_cooperative_cancellation_with_a_live_thread_never_claims_cancelled(
    make_rig: Any, with_boundary: bool, interruption: type[BaseException]
) -> None:
    """S1: the tool port has no native cancel and no termination, so the cancel path stays UNKNOWN."""
    rig = make_rig(boundary=with_boundary)
    state = _State()
    state.metadata[CANCELLATION_REQUESTED_KEY] = True
    rig.interrupt_the_wait(interruption())

    with pytest.raises(interruption):
        rig.run(state)

    assert rig.tool.entered.wait(_SAFETY_WAIT_S) and rig.tool.in_flight == 1
    record = rig.record()
    assert record.physical_state is _PHYS.UNKNOWN
    assert record.intent_state is not ExternalOperationIntentState.TERMINATED
