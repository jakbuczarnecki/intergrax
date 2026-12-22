# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Final

from pydantic import BaseModel, ConfigDict

from intergrax.contracts.lease_claim import LeaseOwnership
from intergrax.contracts.persistence_topology import PersistenceTopology
from intergrax.contracts.validation import validate_content_digest
from intergrax.tools.execution_models import ToolExecutionResult

SCHEMA_TOOL_IDEMPOTENCY_LEDGER_V1: Final = "tool_idempotency_ledger.v1"


class IdempotencyLedgerSchemaError(RuntimeError):
    """Persisted idempotency ledger row has missing or unsupported schema_version."""


class IdempotencyStoredRecordUnreadableError(RuntimeError):
    """
    A ledger row exists but its content cannot be read back (status, claim or stored result).

    Permanent for that key, unlike an unavailable ledger: the invocation may have completed,
    so it must not run again without reconciliation.
    """


# Legacy durable ledger rows without schema_version are intentionally unsupported:
# side-effect / replay semantics cannot be inferred safely from field presence alone.
IDEMPOTENCY_LEDGER_LEGACY_POLICY = "CURRENT_ONLY_FAIL_CLOSED"


def assert_tool_idempotency_ledger_schema_version(schema_version: str | None) -> None:
    if schema_version != SCHEMA_TOOL_IDEMPOTENCY_LEDGER_V1:
        raise IdempotencyLedgerSchemaError(
            f"unsupported idempotency ledger schema version {schema_version!r}; "
            f"expected {SCHEMA_TOOL_IDEMPOTENCY_LEDGER_V1!r}"
        )


class InvocationStatus(str, Enum):  # noqa: UP042 - str() of a StrEnum member differs; persisted values stay as they are
    """
    Persistent invocation state.

    STARTED   — active claim; external effect may be in flight.
    COMPLETED — execution finished and result is stored.
    UNCERTAIN — lease expired without completion; outcome cannot be proven.
    """

    STARTED = "started"
    COMPLETED = "completed"
    UNCERTAIN = "uncertain"


class ClaimOutcome(str, Enum):  # noqa: UP042 - str() of a StrEnum member differs; kept as is
    """Result of an atomic invocation claim attempt."""

    ACQUIRED = "acquired"
    REPLAY_COMPLETED = "replay_completed"
    BLOCKED_ACTIVE = "blocked_active"
    UNCERTAIN = "uncertain"


class InvocationOperationIdentity(BaseModel):
    """Logical operation bound to one idempotency ledger entry (TOOLS-04)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_id: str
    operation_fingerprint: str

    def __init__(self, **data: object) -> None:
        super().__init__(**data)
        if not self.tool_id:
            raise ValueError("tool_id is required for InvocationOperationIdentity")
        validate_content_digest(self.operation_fingerprint)


class InvocationClaim(LeaseOwnership):
    """Active or historical ownership record for one idempotency key."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str
    key: str
    operation_identity: InvocationOperationIdentity | None = None


class ClaimResult(BaseModel):
    """Outcome of ``claim`` including optional ownership or cached replay."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    outcome: ClaimOutcome
    claim: InvocationClaim | None = None
    completed_result: ToolExecutionResult[BaseModel] | None = None


class InvocationUncertaintyError(RuntimeError):
    """External side-effect outcome cannot be determined; reconciliation required."""


class IdempotencyOperationConflictError(RuntimeError):
    """Same tenant/key reused for a different logical operation; replay forbidden."""


class ActiveInvocationClaimError(RuntimeError):
    """Another owner holds a valid active claim."""


class PreEffectSuspendedWorkRecoveryAuthority(BaseModel):
    """Suspended-work claim authority for pre-effect ledger recovery (W2)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    owner_id: str
    fence: int


def validate_pre_effect_recovery_authority(
    recovery_authority: PreEffectSuspendedWorkRecoveryAuthority,
) -> None:
    """Fail closed when suspended-work recovery correlation is missing."""
    if not recovery_authority.owner_id.strip():
        raise ValueError("recovery_authority.owner_id is required for pre-effect recovery.")
    if recovery_authority.fence < 1:
        raise ValueError("recovery_authority.fence must be positive for pre-effect recovery.")


def assert_operation_identity_compatible(
    stored: InvocationOperationIdentity | None,
    requested: InvocationOperationIdentity | None,
) -> None:
    """Fail closed when ledger operation identity does not match the request."""
    if stored is None and requested is None:
        return
    if stored is None or requested is None or stored != requested:
        raise IdempotencyOperationConflictError(
            "Idempotency key is bound to a different logical operation.",
        )


class IdempotencyStore(ABC):
    """
    Ledger-based idempotency port for tool invocations.

    Domain port — exposes ``persistence_topology`` for host deployment qualification.
    Provides duplicate suppression and execution-uncertainty tracking via atomic
    claim/owner/lease/fence semantics (PCM-SIDE-EFFECT-COORDINATION-INTEGRITY).
    """

    @property
    @abstractmethod
    def persistence_topology(self) -> PersistenceTopology:
        """Declared deployment topology this implementation can satisfy."""
        ...

    @abstractmethod
    def get_status(
        self,
        tenant_id: str,
        key: str,
    ) -> InvocationStatus | None:
        """Returns current invocation status or None if not recorded."""
        ...

    @abstractmethod
    def claim(
        self,
        tenant_id: str,
        key: str,
        owner_id: str,
        lease_seconds: int,
        operation_identity: InvocationOperationIdentity | None = None,
    ) -> ClaimResult:
        """
        Atomically acquire invocation ownership or classify existing state.

        Only one active owner may succeed. Expired claims without completion
        transition to UNCERTAIN — they must not be treated as safe retry.

        When ``operation_identity`` is provided, replay requires an exact match;
        a different logical operation under the same key fails closed.
        """
        ...

    @abstractmethod
    def complete_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
        result: ToolExecutionResult[BaseModel],
        completed_ttl_seconds: int | None = None,
    ) -> None:
        """
        Transition STARTED -> COMPLETED when ``claim`` matches current ownership.

        Raises ``StaleClaimError`` when fence or owner is superseded.
        """
        ...

    @abstractmethod
    def renew_lease_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
        lease_seconds: int,
    ) -> InvocationClaim:
        """
        Fenced lease renewal of an active STARTED claim, atomic with every other claim operation.

        Only the current owner with the current fence and a lease that has NOT ended may renew.
        A missing, expired, lost (other owner or fence), COMPLETED, UNCERTAIN or abandoned claim
        raises ``StaleClaimError`` and writes nothing: a renewal never resurrects a claim.

        Moves only the lease end, to ``now + lease_seconds``, and never shortens it. Operation
        identity, the effect-admission state and the fence are preserved. The lease end is not part
        of the ownership match of any store (owner, fence and a live lease are), so a claim returned
        by an earlier renewal, or the original one, still matches ``complete_with_claim`` and the other
        fenced operations. Returns the claim to present next.
        """
        ...

    @abstractmethod
    def mark_uncertain_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
    ) -> None:
        """
        Transition STARTED -> UNCERTAIN when external outcome cannot be proven.

        Raises ``StaleClaimError`` when fence or owner is superseded.
        """
        ...

    @abstractmethod
    def abandon_pre_effect_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
    ) -> None:
        """
        Remove an active STARTED claim when external effect is proven NOT_STARTED.

        Raises ``StaleClaimError`` when fence or owner is superseded.
        """

    @abstractmethod
    def external_effect_may_have_started(
        self,
        tenant_id: str,
        key: str,
    ) -> bool:
        """True when durable ledger records external effect admission (W3 boundary)."""

    @abstractmethod
    def admit_external_effect_may_have_started_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
    ) -> None:
        """
        Durable PRE_EFFECT -> MAY_HAVE_STARTED transition before physical backend effect.

        Raises ``StaleClaimError`` when fence or owner is superseded.
        """

    @abstractmethod
    def reconcile_abandoned_pre_effect_not_started(
        self,
        tenant_id: str,
        key: str,
        operation_identity: InvocationOperationIdentity,
        *,
        recovery_authority: PreEffectSuspendedWorkRecoveryAuthority,
    ) -> bool:
        """
        Clear a STARTED ledger row after process loss before external effect.

        Caller must validate ``recovery_authority`` against the current suspended-work
        claim. Deletes only when durable effect admission has not been recorded.
        Returns True when a pre-effect row was removed, False otherwise.
        """

    @abstractmethod
    def reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
        self,
        tenant_id: str,
        key: str,
        operation_identity: InvocationOperationIdentity,
        *,
        recovery_authority: PreEffectSuspendedWorkRecoveryAuthority,
    ) -> bool:
        """
        Clear STARTED+may_have_started or UNCERTAIN rows after sanctioned redrive admission.

        Caller must validate ``recovery_authority`` against the durable external-operation
        worker execution fence. Returns True when a suspended row was removed.
        """

    @abstractmethod
    def record_started(
        self,
        tenant_id: str,
        key: str,
        lease_seconds: int | None = None,
    ) -> None:
        """
        Legacy STARTED transition without typed ownership.

        Prefer ``claim`` for side-effect coordination. Implementations should
        remain atomic for NONE -> STARTED.
        """

    @abstractmethod
    def record_completed(
        self,
        tenant_id: str,
        key: str,
        result: ToolExecutionResult[BaseModel],
        completed_ttl_seconds: int | None = None,
    ) -> None:
        """Legacy STARTED -> COMPLETED without fence validation."""

    @abstractmethod
    def get_completed_result(
        self,
        tenant_id: str,
        key: str,
    ) -> ToolExecutionResult[BaseModel] | None:
        """Returns previously completed execution result if exists."""
        ...
