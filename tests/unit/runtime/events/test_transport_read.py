# © Artur Czarnecki. All rights reserved.

"""Runtime-owned transport read of task runtime events (FRZ-BND-06, PLAN_T-IGX-043-J section 12.3)."""

from __future__ import annotations

import dataclasses

import pytest
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_event_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.events.stores.memory_runtime_event_store import InMemoryRuntimeEventStore
from intergrax.runtime.events.transport_read import RuntimeEventView, read_task_runtime_event_views

pytestmark = [pytest.mark.unit]


def _event(*, run_id: str, task_id: str, tenant_id: str = "default") -> RuntimeEvent:
    return RuntimeEvent(
        event_id=mint_event_id(),
        event_type=RuntimeEventType.TOOL_REQUESTED,
        phase=ExecutionPhase.STEP_EXECUTION,
        payload={"tool_id": "tool.demo"},
        run_id=run_id,
        task_id=task_id,
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
        tenant_id=tenant_id,
    )


def test_views_carry_the_debug_api_field_values() -> None:
    store = InMemoryRuntimeEventStore()
    task_id = mint_task_id()
    event = _event(run_id=mint_run_id(), task_id=task_id)
    store.append(event, tenant_id="default")

    views = read_task_runtime_event_views(store, task_id=task_id, tenant_id="default", limit=10)

    assert views == (
        RuntimeEventView(
            event_id=event.event_id,
            event_type=event.event_type.value,
            task_id=event.task_id,
            run_id=event.run_id,
            tenant_id=event.tenant_id,
            phase=event.phase.value,
            severity=event.severity.value,
            timestamp=event.timestamp.isoformat(),
            payload=dict(event.payload),
        ),
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        views[0].event_id = "changed"  # type: ignore[misc]


def test_task_without_events_falls_back_to_the_run_with_that_id() -> None:
    store = InMemoryRuntimeEventStore()
    run_id = mint_run_id()
    store.append(_event(run_id=run_id, task_id=mint_task_id()), tenant_id="default")

    views = read_task_runtime_event_views(store, task_id=run_id, tenant_id="default", limit=10)

    assert [view.run_id for view in views] == [run_id]


def test_views_are_scoped_by_tenant_and_limited() -> None:
    store = InMemoryRuntimeEventStore()
    run_id = mint_run_id()
    task_id = mint_task_id()
    for _ in range(3):
        store.append(_event(run_id=run_id, task_id=task_id, tenant_id="tenant-a"), tenant_id="tenant-a")
    store.append(_event(run_id=run_id, task_id=task_id, tenant_id="tenant-b"), tenant_id="tenant-b")

    tenant_a = read_task_runtime_event_views(store, task_id=task_id, tenant_id="tenant-a", limit=2)
    tenant_b = read_task_runtime_event_views(store, task_id=task_id, tenant_id="tenant-b", limit=10)
    other = read_task_runtime_event_views(store, task_id=task_id, tenant_id="tenant-c", limit=10)

    assert len(tenant_a) == 2
    assert all(view.tenant_id == "tenant-a" for view in tenant_a)
    assert [view.tenant_id for view in tenant_b] == ["tenant-b"]
    assert other == ()
