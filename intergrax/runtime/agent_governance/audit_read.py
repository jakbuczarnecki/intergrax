# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Read-only governance audit access."""

from __future__ import annotations

from intergrax.contracts.agent_runtime_governance import GovernanceAuditEvent
from intergrax.contracts.execution_identity import ExecutionId
from intergrax.contracts.governance_audit_read import (
    GovernanceAuditEventSource,
    GovernanceAuditReadIntegrityError,
    GovernanceAuditReadTenantBoundaryError,
)


def _normalize_tenant_id(tenant_id: str) -> str:
    normalized = tenant_id.strip()
    if not normalized:
        raise GovernanceAuditReadIntegrityError("tenant_id must be non-empty")
    return normalized


class InMemoryGovernanceAuditReadAdapter:
    """GovernanceAuditReadPort over an injected in-memory audit sink.

    Once the sink has dropped an event every read is refused: which executions lost events is not known.
    """

    def __init__(
        self,
        sink: GovernanceAuditEventSource,
        *,
        source_id: str = "governance_audit_memory",
    ) -> None:
        self._sink = sink
        self._source_id = source_id

    @property
    def source_id(self) -> str:
        return self._source_id

    def list_audit_events_for_execution(
        self,
        *,
        tenant_id: str,
        execution_id: ExecutionId,
        limit: int,
    ) -> tuple[GovernanceAuditEvent, ...]:
        if limit < 1:
            raise GovernanceAuditReadIntegrityError("limit must be positive")
        scoped_tenant = _normalize_tenant_id(tenant_id)
        matched: list[GovernanceAuditEvent] = []
        events = self._sink.events
        # Read after the events, so a drop in between is seen.
        if self._sink.dropped_event_count > 0:
            raise GovernanceAuditReadIntegrityError(
                "governance audit trail is incomplete: the sink dropped events",
            )
        for event in events:
            if event.execution_id != execution_id:
                continue
            if event.tenant_id != scoped_tenant:
                raise GovernanceAuditReadTenantBoundaryError(
                    "governance audit tenant mismatch for execution scope",
                )
            matched.append(event)
            if len(matched) >= limit:
                break
        matched.sort(key=lambda item: (item.timestamp, item.event_id))
        return tuple(matched)


__all__ = ["InMemoryGovernanceAuditReadAdapter"]
