# © Artur Czarnecki. All rights reserved.

"""``record_plan_failed`` builds the PLAN_FAILED event from explicit values."""

from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.planner_events import record_plan_failed
from intergrax.runtime.events.runtime_event import RuntimeEventType
from intergrax.runtime.execution.host_runtime_config import RuntimeConfig

pytestmark = pytest.mark.unit


@pytest.fixture
def run_id() -> Iterator[str]:
    value = mint_run_id()
    token = bind_active_execution_identity(
        run_id=value,
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    try:
        yield value
    finally:
        reset_active_execution_identity(token)


def test_plan_failed_event_carries_the_explicit_values(run_id: str) -> None:
    bus = RuntimeEventBus(record_history=True)
    task_id = mint_task_id()

    record_plan_failed(
        bus,
        config=RuntimeConfig(llm_adapter=MagicMock()),
        tenant_id="tenant-1",
        run_id=run_id,
        request_metadata={"task_id": task_id},
        error=ValueError("bad plan"),
        failure_kind="parse",
        raw_hash="abc",
    )

    (event,) = bus.history
    assert event.event_type == RuntimeEventType.PLAN_FAILED
    assert event.phase == ExecutionPhase.PLANNING
    assert event.tenant_id == "tenant-1"
    assert event.run_id == run_id
    assert event.task_id == task_id
    assert event.correlation_id == run_id
    assert event.payload == {
        "failure_kind": "parse",
        "error_type": "ValueError",
        "error_message": "bad plan",
        "raw_hash": "abc",
    }
