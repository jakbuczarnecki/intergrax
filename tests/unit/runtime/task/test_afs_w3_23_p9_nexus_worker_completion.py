# © Artur Czarnecki. All rights reserved.

"""AFS-W3-23-P9: a lifecycle store failure after a successful run must not mark the run FAILED."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.task.nexus_worker_execution import NexusWorkerRuntime
from tests.qualification.bg_01.test_bg_01_gates import (
    _completed_task_result,
    _encoded_request,
    _worker_identity,
)

pytestmark = [pytest.mark.unit]


class _Lifecycle:
    def __init__(self, *, fail_completed: bool = False) -> None:
        self.calls: list[str] = []
        self._fail_completed = fail_completed

    def mark_running(self, run_id: str) -> None:
        self.calls.append("running")

    def mark_completed(self, run_id: str, result_payload: dict | None = None) -> None:
        self.calls.append("completed")
        if self._fail_completed:
            raise ConnectionError("lifecycle store down")

    def mark_failed(self, run_id: str, error_type: str, error_message: str) -> None:
        self.calls.append("failed")


def _runtime(lifecycle: _Lifecycle, *, execution_error: Exception | None = None) -> NexusWorkerRuntime:
    port = AsyncMock(spec=HostTaskExecutionPort)
    if execution_error is not None:
        port.execute = AsyncMock(side_effect=execution_error)
    else:
        port.execute = AsyncMock(return_value=_completed_task_result())
    return NexusWorkerRuntime(port, lifecycle=lifecycle)


def _run(runtime: NexusWorkerRuntime) -> None:
    identity = _worker_identity()
    runtime.execute_payload(
        _encoded_request(identity),
        tenant_id=identity.tenant_id,
        run_id=str(identity.run_id),
        execution_identity=identity,
    )


def test_store_failure_in_mark_completed_does_not_mark_a_successful_run_failed() -> None:
    lifecycle = _Lifecycle(fail_completed=True)
    with pytest.raises(ConnectionError):
        _run(_runtime(lifecycle))
    assert "failed" not in lifecycle.calls
    assert lifecycle.calls == ["running", "completed"]


def test_execution_failure_still_marks_the_run_failed() -> None:
    lifecycle = _Lifecycle()
    with pytest.raises(RuntimeError, match="host boom"):
        _run(_runtime(lifecycle, execution_error=RuntimeError("host boom")))
    assert lifecycle.calls == ["running", "failed"]


def test_successful_run_marks_completed_once() -> None:
    lifecycle = _Lifecycle()
    _run(_runtime(lifecycle))
    assert lifecycle.calls == ["running", "completed"]
