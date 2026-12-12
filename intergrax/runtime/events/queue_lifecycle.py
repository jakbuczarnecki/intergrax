# © Artur Czarnecki. All rights reserved.

"""Runtime-owned semantics of queue task lifecycle events (FRZ-BND-06)."""

from __future__ import annotations

from intergrax.contracts.execution_identity import AttemptId, ExecutionId, RunId, TaskId
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.event_catalog import phase_for_event
from intergrax.runtime.events.payloads.canonical import TaskLifecyclePayloadV1
from intergrax.runtime.events.payloads.spine_families import TaskProgressPayloadV1
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType


def _queue_lifecycle_payload(
    *,
    event_type: RuntimeEventType,
    document_task_id: str,
    tenant_id: str,
) -> dict[str, object]:
    """Typed spine envelope plus the queue row identity the bus payload must carry."""
    if event_type is RuntimeEventType.TASK_PROGRESS:
        typed = TaskProgressPayloadV1(
            progress_kind="queue_claim",
            message=document_task_id,
            auxiliary={
                "document_task_id": document_task_id,
                "tenant_id": tenant_id,
            },
        )
    else:
        task_state = "FAILED" if event_type is RuntimeEventType.TASK_FAILED else "SUCCEEDED"
        typed = TaskLifecyclePayloadV1(
            task_state=task_state,
            message=document_task_id,
            source="document_store_task_queue",
        )
    envelope = typed.to_envelope()
    envelope["document_task_id"] = document_task_id
    envelope["tenant_id"] = tenant_id
    return envelope


def record_queue_lifecycle_event(
    bus: RuntimeEventBus,
    *,
    tenant_id: str,
    task_id: TaskId,
    run_id: RunId,
    attempt_id: AttemptId,
    execution_id: ExecutionId,
    document_task_id: str,
    event_type: RuntimeEventType,
) -> None:
    """Record a queue lifecycle event; event types without a catalog phase are not recorded."""
    phase = phase_for_event(event_type)
    if phase is None:
        return
    event = RuntimeEvent(
        tenant_id=tenant_id,
        task_id=task_id,
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
        event_type=event_type,
        phase=phase,
        payload=_queue_lifecycle_payload(
            event_type=event_type,
            document_task_id=document_task_id,
            tenant_id=tenant_id,
        ),
    )
    bus.record(event, tenant_id=tenant_id)
