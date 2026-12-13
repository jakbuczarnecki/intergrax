# © Artur Czarnecki. All rights reserved.

"""R-1: a failed idempotency swap (drain bound expired) never orphans the boundary."""

from __future__ import annotations

from concurrent.futures import Future

import pytest
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvokerShutdownTimeoutError
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundaryClosedError,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from tests.qualification.harness_01.test_harness_01_w2_r6_r2_runtime_tool_invoker_reconfiguration_lifecycle import (
    _admission_request,
    _boundary_acquire_and_release,
    _invoker_with_boundary,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def test_swap_drain_failure_keeps_boundary_owned_and_closable() -> None:
    invoker, boundary = _invoker_with_boundary()
    invoker._close_drain_timeout_seconds = 0.05
    hung: Future = Future()
    invoker._inflight_attempts.add(hung)

    with pytest.raises(RuntimeToolInvokerShutdownTimeoutError):
        invoker.with_idempotency_store(InMemoryIdempotencyStore())

    assert invoker._dependency_attempt_boundary is boundary
    _boundary_acquire_and_release(boundary)

    hung.set_result(None)
    invoker._inflight_attempts.discard(hung)
    invoker.close()
    assert invoker._dependency_attempt_boundary is None
    with pytest.raises(DependencyAttemptExecutionBoundaryClosedError):
        boundary.acquire(_admission_request())
