# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from pydantic import BaseModel

from intergrax.contracts.idempotency_store import (
    ClaimOutcome,
    ClaimResult,
    IdempotencyStore,
    InvocationClaim,
    InvocationOperationIdentity,
    InvocationStatus,
    PreEffectSuspendedWorkRecoveryAuthority,
    assert_operation_identity_compatible,
    validate_pre_effect_recovery_authority,
)
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.contracts.persistence_topology import PersistenceTopology
from intergrax.tools.execution_models import ToolExecutionResult


class _LedgerEntry:
    __slots__ = (
        "status",
        "result",
        "claim",
        "operation_identity",
        "external_effect_may_have_started",
    )

    def __init__(
        self,
        status: InvocationStatus,
        result: ToolExecutionResult[BaseModel] | None,
        claim: InvocationClaim | None,
        operation_identity: InvocationOperationIdentity | None,
        *,
        external_effect_may_have_started: bool = False,
    ) -> None:
        self.status = status
        self.result = result
        self.claim = claim
        self.operation_identity = operation_identity
        self.external_effect_may_have_started = external_effect_may_have_started


class InMemoryIdempotencyStore(IdempotencyStore):
    """Process-local ledger — state is lost on process restart."""

    @property
    def persistence_topology(self) -> PersistenceTopology:
        return PersistenceTopology.PROCESS_LOCAL

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], _LedgerEntry] = {}
        self._lock = threading.Lock()

    def get_status(
        self,
        tenant_id: str,
        key: str,
    ) -> InvocationStatus | None:
        with self._lock:
            entry = self._store.get((tenant_id, key))
            if entry is None:
                return None
            return entry.status

    def claim(
        self,
        tenant_id: str,
        key: str,
        owner_id: str,
        lease_seconds: int,
        operation_identity: InvocationOperationIdentity | None = None,
    ) -> ClaimResult:
        now = datetime.now(UTC)
        lease_expires_at = now + timedelta(seconds=lease_seconds)
        composite_key = (tenant_id, key)

        with self._lock:
            entry = self._store.get(composite_key)
            if entry is None:
                claim = InvocationClaim(
                    tenant_id=tenant_id,
                    key=key,
                    owner_id=owner_id,
                    lease_expires_at=lease_expires_at,
                    fence=1,
                    operation_identity=operation_identity,
                )
                self._store[composite_key] = _LedgerEntry(
                    InvocationStatus.STARTED,
                    None,
                    claim,
                    operation_identity,
                )
                return ClaimResult(outcome=ClaimOutcome.ACQUIRED, claim=claim)

            if entry.status == InvocationStatus.COMPLETED:
                assert_operation_identity_compatible(
                    entry.operation_identity,
                    operation_identity,
                )
                return ClaimResult(
                    outcome=ClaimOutcome.REPLAY_COMPLETED,
                    completed_result=entry.result,
                )

            if entry.status == InvocationStatus.UNCERTAIN:
                return ClaimResult(outcome=ClaimOutcome.UNCERTAIN)

            assert entry.claim is not None
            if entry.claim.lease_expires_at > now:
                # Identity first (contract: a different logical operation fails closed), then ownership.
                assert_operation_identity_compatible(
                    entry.operation_identity,
                    operation_identity,
                )
                if entry.claim.owner_id == owner_id:
                    return ClaimResult(outcome=ClaimOutcome.ACQUIRED, claim=entry.claim)
                return ClaimResult(outcome=ClaimOutcome.BLOCKED_ACTIVE)

            self._store[composite_key] = _LedgerEntry(
                InvocationStatus.UNCERTAIN,
                None,
                entry.claim,
                entry.operation_identity,
            )
            return ClaimResult(outcome=ClaimOutcome.UNCERTAIN)

    def _reject_stale_or_expired_claim(
        self,
        *,
        key: str,
        claim: InvocationClaim,
        current: InvocationClaim,
        now: datetime,
        operation: str,
    ) -> None:
        if current.owner_id != claim.owner_id or current.fence != claim.fence:
            raise StaleClaimError(
                f"Stale {operation} rejected for key={key} fence={claim.fence}.",
            )
        if current.lease_expires_at <= now:
            raise StaleClaimError(
                f"Expired claim rejected for key={key} fence={claim.fence}.",
            )

    def complete_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
        result: ToolExecutionResult[BaseModel],
        completed_ttl_seconds: int | None = None,
    ) -> None:
        del completed_ttl_seconds
        composite_key = (tenant_id, key)
        now = datetime.now(UTC)
        with self._lock:
            entry = self._store.get(composite_key)
            if entry is None or entry.status != InvocationStatus.STARTED or entry.claim is None:
                raise StaleClaimError(
                    f"Cannot complete key={key}: missing or invalid active claim.",
                )
            current = entry.claim
            self._reject_stale_or_expired_claim(
                key=key,
                claim=claim,
                current=current,
                now=now,
                operation="completion",
            )
            self._store[composite_key] = _LedgerEntry(
                InvocationStatus.COMPLETED,
                result,
                current,
                entry.operation_identity,
            )

    def renew_lease_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
        lease_seconds: int,
    ) -> InvocationClaim:
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        composite_key = (tenant_id, key)
        now = datetime.now(UTC)
        with self._lock:
            entry = self._store.get(composite_key)
            if entry is None or entry.status != InvocationStatus.STARTED or entry.claim is None:
                raise StaleClaimError(
                    f"Cannot renew key={key}: missing or invalid active claim.",
                )
            current = entry.claim
            self._reject_stale_or_expired_claim(
                key=key,
                claim=claim,
                current=current,
                now=now,
                operation="lease renewal",
            )
            lease_expires_at = max(current.lease_expires_at, now + timedelta(seconds=lease_seconds))
            renewed = current.model_copy(update={"lease_expires_at": lease_expires_at})
            entry.claim = renewed
            return renewed

    def mark_uncertain_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
    ) -> None:
        composite_key = (tenant_id, key)
        with self._lock:
            entry = self._store.get(composite_key)
            if entry is None or entry.status != InvocationStatus.STARTED or entry.claim is None:
                raise StaleClaimError(
                    f"Cannot mark uncertain key={key}: missing or invalid active claim.",
                )
            current = entry.claim
            self._reject_stale_or_expired_claim(
                key=key,
                claim=claim,
                current=current,
                now=datetime.now(UTC),
                operation="uncertain transition",
            )
            self._store[composite_key] = _LedgerEntry(
                InvocationStatus.UNCERTAIN,
                None,
                current,
                entry.operation_identity,
            )

    def abandon_pre_effect_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
    ) -> None:
        composite_key = (tenant_id, key)
        now = datetime.now(UTC)
        with self._lock:
            entry = self._store.get(composite_key)
            if entry is None or entry.status != InvocationStatus.STARTED or entry.claim is None:
                raise StaleClaimError(
                    f"Cannot abandon key={key}: missing or invalid active claim.",
                )
            current = entry.claim
            self._reject_stale_or_expired_claim(
                key=key,
                claim=claim,
                current=current,
                now=now,
                operation="pre-effect abandon",
            )
            if entry.external_effect_may_have_started:
                raise StaleClaimError(
                    f"Cannot abandon key={key}: external effect admission already durable.",
                )
            del self._store[composite_key]

    def external_effect_may_have_started(
        self,
        tenant_id: str,
        key: str,
    ) -> bool:
        composite_key = (tenant_id, key)
        with self._lock:
            entry = self._store.get(composite_key)
            if entry is None:
                return False
            return entry.external_effect_may_have_started

    def admit_external_effect_may_have_started_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
    ) -> None:
        composite_key = (tenant_id, key)
        now = datetime.now(UTC)
        with self._lock:
            entry = self._store.get(composite_key)
            if entry is None or entry.status != InvocationStatus.STARTED or entry.claim is None:
                raise StaleClaimError(
                    f"Cannot admit effect for key={key}: missing or invalid active claim.",
                )
            current = entry.claim
            self._reject_stale_or_expired_claim(
                key=key,
                claim=claim,
                current=current,
                now=now,
                operation="effect admission",
            )
            if entry.external_effect_may_have_started:
                return
            self._store[composite_key] = _LedgerEntry(
                InvocationStatus.STARTED,
                None,
                current,
                entry.operation_identity,
                external_effect_may_have_started=True,
            )

    def reconcile_abandoned_pre_effect_not_started(
        self,
        tenant_id: str,
        key: str,
        operation_identity: InvocationOperationIdentity,
        *,
        recovery_authority: PreEffectSuspendedWorkRecoveryAuthority,
    ) -> bool:
        validate_pre_effect_recovery_authority(recovery_authority)
        composite_key = (tenant_id, key)
        with self._lock:
            entry = self._store.get(composite_key)
            if entry is None or entry.status != InvocationStatus.STARTED:
                return False
            if entry.external_effect_may_have_started:
                return False
            assert_operation_identity_compatible(
                entry.operation_identity,
                operation_identity,
            )
            del self._store[composite_key]
            return True

    def reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
        self,
        tenant_id: str,
        key: str,
        operation_identity: InvocationOperationIdentity,
        *,
        recovery_authority: PreEffectSuspendedWorkRecoveryAuthority,
    ) -> bool:
        validate_pre_effect_recovery_authority(recovery_authority)
        composite_key = (tenant_id, key)
        with self._lock:
            entry = self._store.get(composite_key)
            if entry is None:
                return False
            assert_operation_identity_compatible(
                entry.operation_identity,
                operation_identity,
            )
            if entry.status == InvocationStatus.UNCERTAIN:
                del self._store[composite_key]
                return True
            if entry.status != InvocationStatus.STARTED:
                return False
            if not entry.external_effect_may_have_started:
                return False
            # A STARTED row whose lease is still live belongs to a running owner: never delete it.
            if entry.claim is not None and entry.claim.lease_expires_at > datetime.now(UTC):
                return False
            del self._store[composite_key]
            return True

    def record_started(
        self,
        tenant_id: str,
        key: str,
        lease_seconds: int | None = None,
    ) -> None:
        lease = lease_seconds if lease_seconds is not None else 300
        owner_id = f"legacy-{uuid4().hex}"
        result = self.claim(tenant_id, key, owner_id, lease)
        if result.outcome == ClaimOutcome.REPLAY_COMPLETED:
            raise RuntimeError(f"Invocation already completed for key={key}")
        if result.outcome == ClaimOutcome.BLOCKED_ACTIVE:
            raise RuntimeError(f"Invocation already started for key={key}")
        if result.outcome == ClaimOutcome.UNCERTAIN:
            raise RuntimeError(
                f"Invocation uncertain for key={key}; reconciliation required.",
            )

    def record_completed(
        self,
        tenant_id: str,
        key: str,
        result: ToolExecutionResult[BaseModel],
        completed_ttl_seconds: int | None = None,
    ) -> None:
        del completed_ttl_seconds
        composite_key = (tenant_id, key)
        with self._lock:
            entry = self._store.get(composite_key)
            if entry is None or entry.status != InvocationStatus.STARTED or entry.claim is None:
                raise RuntimeError("Cannot mark completed without STARTED state.")
            self._store[composite_key] = _LedgerEntry(
                InvocationStatus.COMPLETED,
                result,
                entry.claim,
                entry.operation_identity,
            )

    def get_completed_result(
        self,
        tenant_id: str,
        key: str,
    ) -> ToolExecutionResult[BaseModel] | None:
        with self._lock:
            entry = self._store.get((tenant_id, key))
            if entry is None or entry.status != InvocationStatus.COMPLETED:
                return None
            return entry.result
