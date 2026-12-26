# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Runtime event publishing for NexusLoop (Phase Q-N.1)."""

from __future__ import annotations

from collections.abc import Callable

from intergrax.contracts.execution_evidence.persistence_port import EvidencePersistencePort
from intergrax.contracts.execution_identity import ActiveExecutionIdentity
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.structured_json_value import JsonObject, normalize_structured_json_object
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.persistence_contract import RuntimeEventPersistence
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.events.trace_bridge import (
    runtime_event_from_task_notification,
    runtime_event_from_task_state,
)
from intergrax.runtime.human.escalation import STOP_REASON_PAYLOAD_KEY
from intergrax.runtime.human.pause import CONTROLLED_STOP_REASON_KEY
from intergrax.runtime.nexus.tracing.persistence_models import PersistedRun, RunTraceReader
from intergrax.runtime.observability.journal_export import build_journal_ref_payload
from intergrax.runtime.observability.modality_metrics import build_task_completed_modality_payload
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_state import ControlledStopReason, TaskState, stop_reason_matches_state

# Stops the task state alone names, as the canonical wait projection does.
_REASON_NAMED_BY_STATE = {
    TaskState.CANCELLED: ControlledStopReason.CANCELLED,
    TaskState.WAITING_FOR_HUMAN: ControlledStopReason.WAITING_FOR_HUMAN,
}
# Events that are themselves the cause of the stop that follows them.
_CAUSE_EVENT_REASONS = {
    RuntimeEventType.CANCELLED: ControlledStopReason.CANCELLED,
    RuntimeEventType.HUMAN_APPROVAL_REQUESTED: ControlledStopReason.WAITING_FOR_HUMAN,
}
_RUN_MOVED_ON = (RuntimeEventType.RESUMED, RuntimeEventType.RETRY_STARTED)
_MAX_REMEMBERED_CAUSES = 1024


def _terminal_stop_reason(task: Task) -> ControlledStopReason | None:
    """Reason of the stop the task is in; a completed or running task has none."""
    recorded = task.metadata.get(CONTROLLED_STOP_REASON_KEY)
    reason = next((item for item in ControlledStopReason if item.value == recorded), None)
    if reason is None or not stop_reason_matches_state(reason, task.state):
        reason = _REASON_NAMED_BY_STATE.get(task.state)
    return None if reason is ControlledStopReason.COMPLETED else reason


class NexusRuntimeEventPublisher:
    """Publishes canonical ``RuntimeEvent`` instances on the task event bus."""

    def __init__(
        self,
        event_bus: RuntimeEventBus,
        *,
        current_task: Callable[[], Task | None],
        execution_identity: ActiveExecutionIdentity,
        trace_reader: RunTraceReader | None = None,
        runtime_event_store: EvidencePersistencePort | RuntimeEventPersistence | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._current_task = current_task
        self._execution_identity = execution_identity
        self._trace_reader = trace_reader
        self._runtime_event_store = runtime_event_store
        self._stop_causes: dict[tuple[str, str], str] = {}

    async def publish(self, event: RuntimeEvent, *, task: Task | None = None) -> None:
        await self._deliver(event, task=task)
        self._remember_stop_cause(event)

    async def _deliver(self, event: RuntimeEvent, *, task: Task | None) -> None:
        scoped_task = task or self._current_task()
        if scoped_task is not None:
            from intergrax.runtime.events.w3c_trace_context import inject_w3c_trace_on_event

            event = inject_w3c_trace_on_event(event, scoped_task)
            if not event.tenant_id:
                event = event.model_copy(update={"tenant_id": scoped_task.tenant_id})
        await self._event_bus.publish(event)

    def _remember_stop_cause(self, event: RuntimeEvent) -> None:
        run_id = str(event.run_id)
        if event.event_type in _RUN_MOVED_ON:
            for key in [key for key in self._stop_causes if key[0] == run_id]:
                del self._stop_causes[key]
            return
        reason = _CAUSE_EVENT_REASONS.get(event.event_type)
        recorded = event.payload.get(STOP_REASON_PAYLOAD_KEY) if reason is None else reason.value
        if not isinstance(recorded, str):
            return
        self._stop_causes[(run_id, recorded)] = str(event.event_id)
        while len(self._stop_causes) > _MAX_REMEMBERED_CAUSES:
            del self._stop_causes[next(iter(self._stop_causes))]

    async def publish_terminal(self, task: Task) -> RuntimeEvent:
        run_id, attempt_id = self._execution_identity.require()
        base = runtime_event_from_task_state(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            message="task terminal",
        )
        terminal_payload = self._terminal_payload_for_task(task)
        if terminal_payload:
            merged = {**base.payload, **terminal_payload}
            base = base.model_copy(update={"payload": merged})
        reason = _terminal_stop_reason(task)
        if reason is not None:
            base = base.model_copy(
                update={
                    "payload": {**base.payload, STOP_REASON_PAYLOAD_KEY: reason.value},
                    "parent_event_id": self._stop_causes.get((str(run_id), reason.value)),
                },
            )
        # A terminal event reports a stop; it is not remembered as the cause of the next one.
        await self._deliver(base, task=task)
        return base

    def _read_persisted_run(self, task: Task) -> PersistedRun | None:
        if self._trace_reader is None:
            return None
        try:
            return self._trace_reader.read_run(task.task_id, task.tenant_id)
        except (KeyError, ValueError):
            return None

    def _terminal_payload_for_task(self, task: Task) -> JsonObject:
        persisted = self._read_persisted_run(task)
        if persisted is None:
            return {}
        fragments: dict[str, object] = {}
        modality_payload = build_task_completed_modality_payload(persisted.events)
        if modality_payload is not None:
            fragments.update(modality_payload)
        if self._runtime_event_store is not None:
            journal_ref = build_journal_ref_payload(
                persisted,
                runtime_store=self._runtime_event_store,
            )
            if journal_ref is not None:
                fragments["journal_ref"] = journal_ref
        return normalize_structured_json_object(fragments, field_name="terminal_payload")

    async def publish_from_task_state(
        self,
        task: Task,
        *,
        message: str,
        event_type: RuntimeEventType,
        phase: ExecutionPhase,
        payload: JsonObject | None = None,
    ) -> None:
        run_id, attempt_id = self._execution_identity.require()
        notification_payload = (
            normalize_structured_json_object(payload, field_name="task_state_payload") if payload is not None else None
        )
        event = runtime_event_from_task_notification(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            message=message,
            event_type=event_type,
            phase=phase,
            payload_raw=notification_payload,
        )
        await self.publish(event, task=task)
