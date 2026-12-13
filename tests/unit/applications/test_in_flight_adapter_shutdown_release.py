# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P20 IF-1: release callbacks run even when the inner shutdown raises."""

from __future__ import annotations

import logging

import pytest
from intergrax.fastapi_core.execution.adapters.in_flight_adapter import InFlightExecutionAdapter

pytestmark = [pytest.mark.unit]


class _Inner:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.shutdown_calls: list[bool] = []

    async def start_execution(self, request) -> None:  # pragma: no cover - not used here
        _ = request

    def shutdown(self, wait: bool = True) -> None:
        self.shutdown_calls.append(wait)
        if self.error is not None:
            raise self.error


def test_release_runs_and_original_error_reaches_caller_when_inner_shutdown_raises() -> None:
    released: list[str] = []
    inner = _Inner(RuntimeError("inner shutdown failed"))
    adapter = InFlightExecutionAdapter(inner, release=[lambda: released.append("a"), lambda: released.append("b")])  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="inner shutdown failed"):
        adapter.shutdown()
    assert released == ["a", "b"]
    assert adapter._released is True
    with pytest.raises(RuntimeError):
        adapter.shutdown()  # second call: inner shutdown raises again, release does not run twice
    assert released == ["a", "b"]


def test_release_runs_once_on_normal_shutdown() -> None:
    released: list[str] = []
    adapter = InFlightExecutionAdapter(_Inner(), release=[lambda: released.append("a")])  # type: ignore[arg-type]
    adapter.shutdown()
    adapter.shutdown()
    assert released == ["a"]


def test_release_exception_is_swallowed_logged_and_later_callbacks_still_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    released: list[str] = []

    def boom() -> None:
        raise ValueError("release failed")

    adapter = InFlightExecutionAdapter(_Inner(), release=[boom, lambda: released.append("after")])  # type: ignore[arg-type]
    with caplog.at_level(logging.WARNING):
        adapter.shutdown()
    assert released == ["after"]
    assert any("in_flight_adapter_release_callback_failed" in r.getMessage() for r in caplog.records)
