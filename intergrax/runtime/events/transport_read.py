# © Artur Czarnecki. All rights reserved.

"""Runtime-owned read of task runtime events for transport adapters (FRZ-BND-06).

A transport adapter passes its ``RuntimeEventPersistence`` handle here and maps the returned typed views to its
own response model; it never reads the store or interprets a ``RuntimeEvent`` itself.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from intergrax.runtime.events.persistence_contract import RuntimeEventPersistence
from intergrax.runtime.events.runtime_event import RuntimeEvent


@dataclass(frozen=True)
class RuntimeEventView:
    """Transport-safe projection of one persisted runtime event (field values as the debug API returns them)."""

    event_id: str
    event_type: str
    task_id: str
    run_id: str
    tenant_id: str | None
    phase: str
    severity: str
    timestamp: str
    payload: Mapping[str, Any] = field(default_factory=dict)


def _view_from_event(event: RuntimeEvent) -> RuntimeEventView:
    return RuntimeEventView(
        event_id=event.event_id,
        event_type=event.event_type.value,
        task_id=event.task_id,
        run_id=event.run_id,
        tenant_id=event.tenant_id,
        phase=event.phase.value,
        severity=event.severity.value,
        timestamp=event.timestamp.isoformat(),
        payload=dict(event.payload),
    )


def read_task_runtime_event_views(
    store: RuntimeEventPersistence,
    *,
    task_id: str,
    tenant_id: str,
    limit: int,
) -> tuple[RuntimeEventView, ...]:
    """Tenant-scoped events of ``task_id``; when the task has none, the events of the run with that id."""
    events = store.list_for_task(task_id, tenant_id=tenant_id, limit=limit)
    if not events:
        events = store.list_for_run(task_id, tenant_id=tenant_id, limit=limit)
    return tuple(_view_from_event(event) for event in events)


__all__ = ["RuntimeEventView", "read_task_runtime_event_views"]
