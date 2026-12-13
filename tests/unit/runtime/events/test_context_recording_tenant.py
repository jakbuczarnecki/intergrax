# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P19: context recording events carry the active tenant (commit 6003cb0db).

Covers the four recorders that were a declared gap in the V5 record: candidate collected,
candidate dropped, validation failed and assembly. Real recording path: the active recorder
binding supplies the tenant and the events are recorded on a real ``RuntimeEventBus``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.runtime.events.active_runtime_event_recorder import (
    bind_active_runtime_event_recorder,
    reset_active_runtime_event_recorder,
)
from intergrax.runtime.events.context_skill_recording import (
    record_context_assembly,
    record_context_candidate_collected,
    record_context_candidate_dropped,
    record_context_validation_failed,
)
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.runtime_event import RuntimeEventType
from intergrax.runtime.nexus.context.context_budget import ContextTrimResult

pytestmark = [pytest.mark.unit]


@contextmanager
def _active(bus: RuntimeEventBus, tenant: str | None) -> Iterator[tuple[str, str]]:
    task_id, run_id = mint_task_id(), mint_run_id()
    token = bind_active_execution_identity(
        run_id=run_id, attempt_id=mint_attempt_id(), execution_id=mint_execution_id(), task_id=task_id
    )
    binding = bind_active_runtime_event_recorder(bus, tenant_id=tenant) if tenant is not None else None
    try:
        yield task_id, run_id
    finally:
        if binding is not None:
            reset_active_runtime_event_recorder(binding)
        reset_active_execution_identity(token)


def _collected(bus: RuntimeEventBus, task_id: str, run_id: str) -> None:
    record_context_candidate_collected(bus, task_id=task_id, run_id=run_id, provider_id="p", fragment_count=2)


def _dropped(bus: RuntimeEventBus, task_id: str, run_id: str) -> None:
    record_context_candidate_dropped(bus, task_id=task_id, run_id=run_id, provider_id="p", drop_reason="budget")


def _validation_failed(bus: RuntimeEventBus, task_id: str, run_id: str) -> None:
    record_context_validation_failed(bus, task_id=task_id, run_id=run_id, errors=["rule-1"])


def _assembly(bus: RuntimeEventBus, task_id: str, run_id: str) -> None:
    # trimmed=True emits CONTEXT_TRIMMED, which takes the active tenant when metadata has none.
    trim = ContextTrimResult(message="x", trimmed=True, original_chars=100, final_chars=10)
    record_context_assembly(bus, task_id=task_id, run_id=run_id, node_id="n1", agent_id="a1", trim=trim, metadata={})


_CASES: list[tuple[str, Callable[[RuntimeEventBus, str, str], None], RuntimeEventType]] = [
    ("collected", _collected, RuntimeEventType.CONTEXT_CANDIDATE_COLLECTED),
    ("dropped", _dropped, RuntimeEventType.CONTEXT_CANDIDATE_DROPPED),
    ("validation_failed", _validation_failed, RuntimeEventType.CONTEXT_VALIDATION_FAILED),
    ("assembly", _assembly, RuntimeEventType.CONTEXT_TRIMMED),
]


@pytest.mark.parametrize(("name", "emit", "event_type"), _CASES, ids=[c[0] for c in _CASES])
def test_context_recorder_event_carries_the_active_tenant(
    name: str, emit: Callable[[RuntimeEventBus, str, str], None], event_type: RuntimeEventType
) -> None:
    bus = RuntimeEventBus(record_history=True)
    with _active(bus, "tenant-a") as (task_id, run_id):
        emit(bus, task_id, run_id)
    events = [e for e in bus.history if e.event_type == event_type]
    assert len(events) == 1, name
    assert events[0].tenant_id == "tenant-a"


@pytest.mark.parametrize(("name", "emit", "event_type"), _CASES, ids=[c[0] for c in _CASES])
def test_negative_control_missing_or_other_tenant_is_detected(
    name: str, emit: Callable[[RuntimeEventBus, str, str], None], event_type: RuntimeEventType
) -> None:
    # No tenant bound: the event is unscoped, so the positive assertion above would fail.
    bus_none = RuntimeEventBus(record_history=True)
    with _active(bus_none, None) as (task_id, run_id):
        emit(bus_none, task_id, run_id)
    unscoped = [e for e in bus_none.history if e.event_type == event_type]
    assert len(unscoped) == 1, name
    assert unscoped[0].tenant_id is None
    assert unscoped[0].tenant_id != "tenant-a"

    # A different tenant bound: the event carries that one, not "tenant-a".
    bus_other = RuntimeEventBus(record_history=True)
    with _active(bus_other, "tenant-b") as (task_id, run_id):
        emit(bus_other, task_id, run_id)
    other = [e for e in bus_other.history if e.event_type == event_type]
    assert other[0].tenant_id == "tenant-b"
    assert other[0].tenant_id != "tenant-a"


def test_assembled_event_takes_the_tenant_from_metadata() -> None:
    bus = RuntimeEventBus(record_history=True)
    with _active(bus, "tenant-a") as (task_id, run_id):
        trim = ContextTrimResult(message="x", trimmed=False, original_chars=10, final_chars=10)
        record_context_assembly(
            bus,
            task_id=task_id,
            run_id=run_id,
            node_id="n1",
            agent_id="a1",
            trim=trim,
            metadata={"tenant_id": "tenant-m"},
        )
    assembled = [e for e in bus.history if e.event_type == RuntimeEventType.CONTEXT_ASSEMBLED]
    assert len(assembled) == 1
    assert assembled[0].tenant_id == "tenant-m"
