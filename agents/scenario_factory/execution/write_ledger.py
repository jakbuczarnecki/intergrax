# © Artur Czarnecki. All rights reserved.

"""One effect under one key in the platform ``IdempotencyStore``, checked before any repeat."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from uuid import uuid4

from intergrax.contracts.idempotency_store import (
    ClaimOutcome,
    ClaimResult,
    IdempotencyStore,
    InvocationClaim,
    InvocationOperationIdentity,
)
from intergrax.contracts.tool_execution_outcome import ToolExecutionResult
from pydantic import BaseModel, ConfigDict

from .errors import ActionRefused
from .write_ports import ConnectorError, LookupStatus, RedriveAdmission

_LEASE_SECONDS = 120


class WriteReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal_digest: str


@dataclass(frozen=True, slots=True)
class Effect:
    """What is done, how it is checked and under which identity."""

    tenant_id: str
    key: str
    tool_id: str
    fingerprint: str
    proposal_digest: str
    precondition: Callable[[], None]
    perform: Callable[[], Awaitable[None]]
    lookup: Callable[[], LookupStatus]


@dataclass(frozen=True, slots=True)
class EffectResult:
    status: LookupStatus
    replayed: bool
    acknowledged: bool
    connector_error: str | None = None


def _checked(effect: Effect) -> tuple[LookupStatus, str | None]:
    try:
        return effect.lookup(), None
    except ConnectorError as exc:
        return LookupStatus.UNKNOWN, exc.code


class WriteLedger:
    def __init__(self, store: IdempotencyStore, redrive: RedriveAdmission | None) -> None:
        self._store = store
        self._redrive = redrive

    def _claim(self, effect: Effect, owner_id: str) -> ClaimResult:
        identity = InvocationOperationIdentity(tool_id=effect.tool_id, operation_fingerprint=effect.fingerprint)
        return self._store.claim(effect.tenant_id, effect.key, owner_id, _LEASE_SECONDS, identity)

    async def run(self, effect: Effect) -> EffectResult:
        """Do the effect at most once; an uncertain earlier attempt is looked up, never resent blind."""
        owner_id = f"sfx-write-{uuid4().hex}"
        claimed = self._claim(effect, owner_id)
        if claimed.outcome is ClaimOutcome.UNCERTAIN:
            status, error = _checked(effect)
            if status is LookupStatus.APPLIED:
                return EffectResult(status, replayed=True, acknowledged=False)
            if status is LookupStatus.UNKNOWN:
                return EffectResult(status, replayed=False, acknowledged=False, connector_error=error)
            self._reopen(effect)
            claimed = self._claim(effect, owner_id)
        if claimed.outcome is ClaimOutcome.REPLAY_COMPLETED:
            return EffectResult(LookupStatus.APPLIED, replayed=True, acknowledged=False)
        if claimed.outcome is not ClaimOutcome.ACQUIRED or claimed.claim is None:
            raise ActionRefused("sfx.action.in_progress", "this write is running; check again when it has ended")
        return await self._perform(effect, claimed.claim)

    def _reopen(self, effect: Effect) -> None:
        authority = None if self._redrive is None else self._redrive.admit(effect.tenant_id, effect.key)
        identity = InvocationOperationIdentity(tool_id=effect.tool_id, operation_fingerprint=effect.fingerprint)
        if authority is None or not self._store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
            effect.tenant_id, effect.key, identity, recovery_authority=authority
        ):
            raise ActionRefused(
                "sfx.action.repeat_not_admitted",
                "the earlier attempt is uncertain and not found in the system; a recovery owner must admit a repeat",
            )

    async def _perform(self, effect: Effect, claim: InvocationClaim) -> EffectResult:
        admitted = False
        completed = False
        try:
            effect.precondition()
            self._store.admit_external_effect_may_have_started_with_claim(effect.tenant_id, effect.key, claim)
            admitted = True
            error: str | None = None
            try:
                await effect.perform()
            except ConnectorError as exc:
                error = exc.code
            status, lookup_error = _checked(effect)
            if status is LookupStatus.APPLIED:
                receipt = ToolExecutionResult.ok(WriteReceipt(proposal_digest=effect.proposal_digest))
                self._store.complete_with_claim(effect.tenant_id, effect.key, claim, receipt)
                completed = True
            return EffectResult(status, False, error is None, error or lookup_error)
        finally:
            if not admitted:
                self._store.abandon_pre_effect_with_claim(effect.tenant_id, effect.key, claim)
            elif not completed:
                self._store.mark_uncertain_with_claim(effect.tenant_id, effect.key, claim)
