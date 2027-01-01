# © Artur Czarnecki. All rights reserved.

"""Ports of the governed write path that the platform does not own for a customer system.

The connector resolves the connection reference itself; the factory never sees the credential.
No platform contract offers a dry run, a lookup of an applied write or the admission of a
repeat from outside a run worker, so the factory states them here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from intergrax.contracts.idempotency_store import PreEffectSuspendedWorkRecoveryAuthority

from .action_records import ActionParameter


class ConnectorError(RuntimeError):
    """A coded failure of a connector; ``code`` is stable and carries no customer content."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class LookupStatus(StrEnum):
    APPLIED = "APPLIED"
    NOT_APPLIED = "NOT_APPLIED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class WriteRequest:
    connection_ref: str
    operation_id: str
    resource: str
    parameters: tuple[ActionParameter, ...]


@dataclass(frozen=True, slots=True)
class DryRunResult:
    before_digest: str
    planned_changes: tuple[str, ...]


class WriteConnector(Protocol):
    def dry_run(self, request: WriteRequest) -> DryRunResult:
        """What the write would change; changes nothing."""
        ...

    def apply(self, request: WriteRequest, *, idempotency_key: str) -> None:
        """Perform the write under ``idempotency_key``; ``ConnectorError`` when it did not confirm."""

    def lookup(self, idempotency_key: str) -> LookupStatus:
        """Whether the system holds the write of this key; ``UNKNOWN`` when it cannot tell."""
        ...


class RedriveAdmission(Protocol):
    """Who may declare an uncertain write dead so it can be sent again."""

    def admit(self, tenant_id: str, idempotency_key: str) -> PreEffectSuspendedWorkRecoveryAuthority | None:
        """The fenced recovery authority, or ``None`` to refuse the repeat."""
