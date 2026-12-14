# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Persistent evidence when terminal diagnostics fail (DIAG-FOUNDATION-3)."""

from __future__ import annotations

import hashlib
from datetime import datetime

from intergrax.contracts.event_severity import EventSeverity
from intergrax.contracts.execution_evidence.persistence_boundary_errors import (
    EvidencePersistenceBoundaryError,
)
from intergrax.contracts.execution_identity import (
    AttemptId,
    EventId,
    RunId,
    TaskId,
    validate_event_id,
    validate_run_id,
)
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.event_kind_registry import register_event_kind
from intergrax.runtime.events.payload_registry import runtime_event_with_payload
from intergrax.runtime.events.payloads.platform_families import (
    DiagnosticSubsystemFailurePayloadV1,
)
from intergrax.runtime.events.persistence_contract import RuntimeEventPersistence
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.events.spine_consolidation import build_platform_signal_event

PLATFORM_DIAGNOSTIC_SUBSYSTEM_FAILURE_KIND = "platform.diagnostic.subsystem_failure"
_DIAGNOSTIC_SUBSYSTEM_FAILURE_SOURCE = "terminal_execution_diagnostics"


def _register_diagnostic_subsystem_failure_event_kind() -> None:
    register_event_kind(
        PLATFORM_DIAGNOSTIC_SUBSYSTEM_FAILURE_KIND,
        DiagnosticSubsystemFailurePayloadV1.schema_id,
    )


_register_diagnostic_subsystem_failure_event_kind()


def diagnostic_subsystem_failure_event_id(*, run_id: RunId, attempt_id: AttemptId) -> EventId:
    """Deterministic id so one terminal execution emits at most one failure record."""
    digest = hashlib.sha256(f"{PLATFORM_DIAGNOSTIC_SUBSYSTEM_FAILURE_KIND}:{run_id}:{attempt_id}".encode()).hexdigest()[
        :32
    ]
    return validate_event_id(f"evt_{digest}")


def is_diagnostic_subsystem_failure_event(event: RuntimeEvent) -> bool:
    return (
        event.event_type is RuntimeEventType.DOMAIN_SIGNAL
        and event.event_kind == PLATFORM_DIAGNOSTIC_SUBSYSTEM_FAILURE_KIND
    )


def diagnostic_subsystem_failure_observed_for_run(
    store: RuntimeEventPersistence,
    *,
    tenant_id: str,
    run_id: RunId | str,
) -> bool:
    """Return whether terminal diagnostics failure evidence exists for a run."""
    resolved_run_id = validate_run_id(run_id)
    return any(
        is_diagnostic_subsystem_failure_event(event)
        for event in store.list_for_run(resolved_run_id, tenant_id=tenant_id)
    )


def record_diagnostic_subsystem_failure(
    event_bus: RuntimeEventBus,
    *,
    tenant_id: str,
    task_id: TaskId,
    run_id: RunId,
    error_type: str,
    observed_at: datetime,
) -> RuntimeEvent:
    """
    Persist terminal diagnostic subsystem failure on the RuntimeEvent journal.

    Must not route through DiagnosticOrchestrator or other diagnostic write paths.
    """
    safe_error_type = (error_type or "Exception").strip() or "Exception"
    typed_payload = DiagnosticSubsystemFailurePayloadV1(
        error_type=safe_error_type,
        source=_DIAGNOSTIC_SUBSYSTEM_FAILURE_SOURCE,
    )
    event = build_platform_signal_event(
        kind=PLATFORM_DIAGNOSTIC_SUBSYSTEM_FAILURE_KIND,
        task_id=str(task_id),
        run_id=str(run_id),
        tenant_id=tenant_id,
        severity=EventSeverity.ERROR,
        correlation_id=str(task_id),
    )
    event = runtime_event_with_payload(event, typed_payload)
    event = event.model_copy(
        update={
            "event_id": diagnostic_subsystem_failure_event_id(
                run_id=run_id,
                attempt_id=event.attempt_id,
            ),
            "timestamp": observed_at,
        }
    )
    try:
        event_bus.record(event, tenant_id=tenant_id)
    except EvidencePersistenceBoundaryError:
        accepted = _accepted_equivalent_failure(
            event_bus,
            event=event,
            tenant_id=tenant_id,
            error_type=safe_error_type,
        )
        if accepted is None:
            raise
        return accepted
    return event


def _accepted_equivalent_failure(
    event_bus: RuntimeEventBus,
    *,
    event: RuntimeEvent,
    tenant_id: str,
    error_type: str,
) -> RuntimeEvent | None:
    """Return the already accepted record of this execution when it reports the same failure.

    One terminal execution (run and attempt) owns one failure record, and the first one is
    authoritative, timestamp included. A later report of the same failure type, also one racing a
    concurrent caller, resolves to it. The record is read back for the same tenant only, so another
    tenant's record never counts. A record that differs in anything but the observation time
    (for example another ``error_type``) is a genuine conflict and the persistence error stands.
    """
    persistence = event_bus.persistence
    if persistence is None:
        return None
    positioned = persistence.get_by_event_id(tenant_id=tenant_id, event_id=event.event_id)
    if positioned is None:
        return None
    accepted = positioned.event
    if not is_diagnostic_subsystem_failure_event(accepted):
        return None
    if accepted.model_copy(update={"timestamp": event.timestamp}) != event:
        return None
    return accepted


__all__ = [
    "PLATFORM_DIAGNOSTIC_SUBSYSTEM_FAILURE_KIND",
    "diagnostic_subsystem_failure_event_id",
    "diagnostic_subsystem_failure_observed_for_run",
    "is_diagnostic_subsystem_failure_event",
    "record_diagnostic_subsystem_failure",
]
