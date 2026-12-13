# © Artur Czarnecki. All rights reserved.

"""AFS-W2-03-P6 (EDER-D-0072): both branches of ``RuntimeToolInvoker._execute_once`` classify a
failed physical attempt identically (cooperative cancellation, uncertain, plain failure), including
the late-completion path of the dependency-boundary branch.

Deterministic: the physical future is a controlled fake; no sleeps are used as synchronisation.
"""

from __future__ import annotations

from concurrent.futures import Future as ConcurrentFuture
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Literal

import pytest
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyOverloadMode,
    DependencyConcurrencyPolicy,
)
from intergrax.contracts.external_operation_cancellation import ExternalOperationPhysicalState
from intergrax.runtime.cancellation.coordinator import CANCELLATION_REQUESTED_KEY
from intergrax.runtime.external_operations.external_operation_ownership import (
    ProcessLocalExternalOperationOwner,
)
from intergrax.runtime.external_operations.external_operation_state_store import (
    InMemoryExternalOperationStateStore,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
)
from intergrax.runtime.resilience.local_dependency_concurrency_admission import (
    LocalDependencyConcurrencyAdmission,
)
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from pydantic import BaseModel
from testing_support.builder import canonical_governed_execution_scope, canonical_run_id_for_tests

# Loading the side-effect-safety helper module first avoids a circular import (see the C0 module).
from tests.unit.runtime.tools import test_tools_side_effect_safety as _helpers  # noqa: F401

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_RUN_ID = canonical_run_id_for_tests("tool-life-p6-symmetry")
_TOOL_ID = "p6.symmetry"
_PHYS = ExternalOperationPhysicalState

Branch = Literal["no_boundary", "boundary"]
Path = Literal["normal", "late_completion"]
Kind = Literal["cancellation_requested", "uncertain", "plain"]


class _In(BaseModel):
    value: int


class _Out(BaseModel):
    value: int


class _Handler:
    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        return _Out(value=request.input.value)


class _State:
    tenant_id = "tenant-p6"
    run_id = _RUN_ID
    task_id = None

    def __init__(self, *, cancellation_requested: bool) -> None:
        metadata: dict[str, object] = {CANCELLATION_REQUESTED_KEY: True} if cancellation_requested else {}
        self.request = type("Req", (), {"metadata": metadata})()


class _FailedFuture(ConcurrentFuture[_Out]):
    """Already failed worker future; optionally reports a caller timeout on the first wait."""

    def __init__(self, exc: BaseException, *, caller_times_out: bool) -> None:
        super().__init__()
        self._caller_times_out = caller_times_out
        self.set_running_or_notify_cancel()
        self.set_exception(exc)

    def result(self, timeout: float | None = None) -> _Out:
        if timeout is not None and self._caller_times_out:
            raise FuturesTimeoutError()
        return super().result(timeout)


def _exception_for(kind: Kind) -> BaseException:
    if kind == "uncertain":
        return RuntimeError("http_transport_error: connection reset")
    return RuntimeError("p6-plain-failure")


def _boundary() -> DependencyAttemptExecutionBoundary:
    identity = DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value=_TOOL_ID)
    return DependencyAttemptExecutionBoundary(
        LocalDependencyConcurrencyAdmission(
            {
                identity: DependencyConcurrencyPolicy(
                    max_concurrent_calls=1,
                    overload_mode=DependencyConcurrencyOverloadMode.WAIT_WITH_TIMEOUT,
                    wait_timeout_seconds=5.0,
                ),
            }
        )
    )


def _run(
    monkeypatch: pytest.MonkeyPatch, *, branch: Branch, path: Path, kind: Kind
) -> dict[object, ExternalOperationPhysicalState]:
    store = InMemoryExternalOperationStateStore()
    registry = ToolRegistry()
    contract = ToolContract(
        tool_id=_TOOL_ID,
        name="p6",
        description="",
        input_schema=_In,
        output_schema=_Out,
        error_mapping={},
        side_effects=True,
    )
    registry.register(contract, _Handler())
    boundary = _boundary() if branch == "boundary" else None
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=RegistryToolExecutor(registry),
        external_operation_store=store,
        external_operation_owner=ProcessLocalExternalOperationOwner.mint(),
        dependency_attempt_boundary=boundary,
    )
    exc = _exception_for(kind)
    future = _FailedFuture(exc, caller_times_out=path == "late_completion")

    def _submit(request: object, *, timeout_s: float) -> ConcurrentFuture[_Out]:
        return future

    monkeypatch.setattr(invoker, "_submit_physical_attempt", _submit)
    monkeypatch.setattr(invoker, "_require_current_attempt_authorization", lambda **_: None)
    request = ToolExecutionRequest(run_id=_RUN_ID, step_id="1", tool_id=_TOOL_ID, input=_In(value=1))
    state = _State(cancellation_requested=kind == "cancellation_requested")
    try:
        with canonical_governed_execution_scope(_RUN_ID):
            with pytest.raises(RuntimeError) as excinfo:
                invoker._execute_once(state, "agent", contract, request)  # type: ignore[arg-type]  # noqa: SLF001
        assert excinfo.value is exc
    finally:
        invoker.close()
        if boundary is not None:
            boundary.close()
    return {key: rec.physical_state for key, rec in store._records.items()}  # noqa: SLF001


_EXPECTED: dict[Kind, ExternalOperationPhysicalState] = {
    # Without a bound termination port the cancellation completes as UNKNOWN (not FAILED).
    "cancellation_requested": _PHYS.UNKNOWN,
    "uncertain": _PHYS.UNKNOWN,
    "plain": _PHYS.FAILED,
}

_CASES = [
    pytest.param("no_boundary", "normal", id="no_boundary-normal"),
    pytest.param("boundary", "normal", id="boundary-normal"),
    pytest.param("boundary", "late_completion", id="boundary-late_completion"),
]


@pytest.mark.parametrize(("branch", "path"), _CASES)
@pytest.mark.parametrize("kind", ["cancellation_requested", "uncertain", "plain"])
def test_failed_physical_attempt_terminal_is_identical_across_branches_and_paths(
    monkeypatch: pytest.MonkeyPatch, branch: Branch, path: Path, kind: Kind
) -> None:
    states = _run(monkeypatch, branch=branch, path=path, kind=kind)
    assert list(states.values()) == [_EXPECTED[kind]]
