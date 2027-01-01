# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Read-only governance audit/decision facts (GV-01 read seam)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from intergrax.contracts.agent_runtime_governance import GovernanceAuditEvent
from intergrax.contracts.execution_identity import ExecutionId


class GovernanceAuditReadError(Exception):
    """Typed governance audit read failure — no secret-bearing strings as ABI."""


class GovernanceAuditReadTenantBoundaryError(GovernanceAuditReadError):
    """Recorded audit fact tenant does not match the scoped read query."""


class GovernanceAuditReadIntegrityError(GovernanceAuditReadError):
    """Recorded audit fact identity does not match scoped read query."""


# Version of the ``GovernanceAuditEventSource`` shape. 1.0.0: ``events`` and ``dropped_event_count``; a sink
# without the count fails at its first read.
GOVERNANCE_AUDIT_EVENT_SOURCE_VERSION = "1.0.0"


@runtime_checkable
class GovernanceAuditEventSource(Protocol):
    """A bounded audit event holder that says how much of its trail it no longer has."""

    @property
    def events(self) -> tuple[GovernanceAuditEvent, ...]: ...

    @property
    def dropped_event_count(self) -> int:
        """Events no longer in ``events``; above zero the view is incomplete."""
        ...


@runtime_checkable
class GovernanceAuditReadPort(Protocol):
    """Returns recorded governance decisions for an execution — no re-evaluation."""

    @property
    def source_id(self) -> str: ...

    def list_audit_events_for_execution(
        self,
        *,
        tenant_id: str,
        execution_id: ExecutionId,
        limit: int,
    ) -> tuple[GovernanceAuditEvent, ...]: ...


__all__ = [
    "GOVERNANCE_AUDIT_EVENT_SOURCE_VERSION",
    "GovernanceAuditEventSource",
    "GovernanceAuditReadError",
    "GovernanceAuditReadIntegrityError",
    "GovernanceAuditReadPort",
    "GovernanceAuditReadTenantBoundaryError",
]
