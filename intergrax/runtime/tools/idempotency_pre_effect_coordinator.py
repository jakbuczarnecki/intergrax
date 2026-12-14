# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from intergrax.contracts.idempotency_store import (
    ActiveInvocationClaimError,
    ClaimOutcome,
    ClaimResult,
    IdempotencyStore,
    InvocationClaim,
    InvocationOperationIdentity,
    InvocationUncertaintyError,
    PreEffectSuspendedWorkRecoveryAuthority,
    validate_pre_effect_recovery_authority,
)
from intergrax.contracts.tracing import TraceComponent, TraceLevel
from intergrax.runtime.execution.idempotency_runtime_state_bridge import (
    RuntimeErrorCode,
    RuntimeStateContract,
)
from intergrax.runtime.tools.ledger_claim_heartbeat import LedgerClaimHeartbeat
from intergrax.runtime.tools.operation_identity import (
    compute_invocation_operation_identity,
)
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.execution_models import (
    ToolEffectCertainty,
    ToolExecutionRequest,
    ToolExecutionResult,
)

if TYPE_CHECKING:
    from pydantic import BaseModel as PydanticBaseModel

_DEFAULT_LEASE_SECONDS = 300
# The beat thread only runs one short store call per interval; a bounded join keeps a caller thread
# (possibly one serving an event loop) from waiting long on a hung store.
_RENEWAL_JOIN_SECONDS = 5.0


def classify_idempotency_outcome(
    contract: ToolContract,
    result: ToolExecutionResult[BaseModel],
) -> Literal["safe_terminal", "uncertain"]:
    """Classify ledger terminal transition for a side-effect tool invocation."""
    if not contract.side_effects:
        return "safe_terminal"
    if result.success:
        return "safe_terminal"
    if result.effect_certainty == ToolEffectCertainty.NOT_STARTED:
        return "safe_terminal"
    return "uncertain"


class PreEffectClaimContext(BaseModel):
    """Request-scoped idempotency claim handle for one invocation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str
    key: str
    claim: InvocationClaim


class PreEffectClaimRenewal:
    """Keeps one pre-effect claim alive while its invocation runs (one ``LedgerClaimHeartbeat``).

    ``stop`` ends the beat (idempotent) and returns the claim context to present for every later
    ledger call; the invoker calls it at the top of every
    ``except`` handler and right after the effect returns, always before any settlement.
    """

    def __init__(
        self,
        *,
        store: IdempotencyStore,
        claim_context: PreEffectClaimContext,
        lease_seconds: int,
        interval_seconds: float,
    ) -> None:
        self._claim_context = claim_context
        self._heartbeat = LedgerClaimHeartbeat(
            store,
            claim_context.claim,
            lease_seconds=lease_seconds,
            interval_seconds=interval_seconds,
            join_seconds=_RENEWAL_JOIN_SECONDS,
        )
        self._heartbeat.start()

    def stop(self) -> PreEffectClaimContext:
        claim = self._heartbeat.stop()
        if claim is not self._claim_context.claim:
            self._claim_context = self._claim_context.model_copy(update={"claim": claim})
        return self._claim_context


class PreEffectCoordinationResult(BaseModel):
    """Typed pre-effect idempotency decision before external tool execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    outcome: ClaimOutcome
    claim_context: PreEffectClaimContext | None = None
    replay_result: ToolExecutionResult[BaseModel] | None = None


class IdempotencyPreEffectCoordinator:
    """
    Idempotency coordination immediately before external tool effects.

    Owns claim acquisition, replay disposition, and post-effect ledger finalization.
    Does not execute tools, evaluate governance, or persist claims on shared state.
    """

    def __init__(
        self,
        *,
        idempotency_store: IdempotencyStore,
        lease_seconds: int = _DEFAULT_LEASE_SECONDS,
        renewal_interval_seconds: float | None = None,
    ) -> None:
        self._store = idempotency_store
        self._lease_seconds = lease_seconds
        self._renewal_interval_seconds = (
            renewal_interval_seconds if renewal_interval_seconds is not None else lease_seconds / 3
        )

    def start_claim_renewal(
        self,
        *,
        claim_context: PreEffectClaimContext,
    ) -> PreEffectClaimRenewal:
        """Start renewing the claim every third of the lease until ``stop`` is called."""
        return PreEffectClaimRenewal(
            store=self._store,
            claim_context=claim_context,
            lease_seconds=self._lease_seconds,
            interval_seconds=self._renewal_interval_seconds,
        )

    def before_external_effect(
        self,
        *,
        state: RuntimeStateContract,
        contract: ToolContract,
        request: ToolExecutionRequest[PydanticBaseModel],
    ) -> PreEffectCoordinationResult:
        tenant_id = state.tenant_id
        key = request.idempotency_key
        if key is None:
            raise RuntimeError("Idempotency key is required for side-effect coordination.")
        owner_id = f"invoker-{uuid4().hex}"
        operation_identity = compute_invocation_operation_identity(
            request.tool_id,
            request.input,
        )

        claim_result = self._store.claim(
            tenant_id,
            key,
            owner_id,
            self._lease_seconds,
            operation_identity=operation_identity,
        )
        return self._to_coordination_result(
            state=state,
            contract=contract,
            request=request,
            claim_result=claim_result,
            tenant_id=tenant_id,
            key=key,
        )

    def before_external_effect_sanctioned_physical_redrive(
        self,
        *,
        state: RuntimeStateContract,
        contract: ToolContract,
        request: ToolExecutionRequest[PydanticBaseModel],
        recovery_authority: PreEffectSuspendedWorkRecoveryAuthority,
    ) -> PreEffectCoordinationResult:
        validate_pre_effect_recovery_authority(recovery_authority)
        tenant_id = state.tenant_id
        key = request.idempotency_key
        if key is None:
            raise RuntimeError(
                "Idempotency key is required for sanctioned physical redrive.",
            )
        operation_identity = compute_invocation_operation_identity(
            request.tool_id,
            request.input,
        )
        self._store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
            tenant_id,
            key,
            operation_identity,
            recovery_authority=recovery_authority,
        )
        return self.before_external_effect(
            state=state,
            contract=contract,
            request=request,
        )

    def after_external_effect(
        self,
        *,
        claim_context: PreEffectClaimContext,
        contract: ToolContract,
        result: ToolExecutionResult[BaseModel],
    ) -> None:
        outcome_kind = classify_idempotency_outcome(contract, result)
        if outcome_kind == "safe_terminal":
            self._store.complete_with_claim(
                claim_context.tenant_id,
                claim_context.key,
                claim_context.claim,
                result,
            )
        else:
            self._store.mark_uncertain_with_claim(
                claim_context.tenant_id,
                claim_context.key,
                claim_context.claim,
            )

    def on_post_claim_exception(
        self,
        *,
        claim_context: PreEffectClaimContext,
        contract: ToolContract,
        effect_may_have_started: bool,
    ) -> None:
        """Finalize ledger after an unexpected live-process failure post-claim."""
        del contract
        if effect_may_have_started:
            self._store.mark_uncertain_with_claim(
                claim_context.tenant_id,
                claim_context.key,
                claim_context.claim,
            )
            return

        safe_failure = ToolExecutionResult.fail(
            RuntimeErrorCode.TOOL_ERROR,
            "Tool invocation failed before external effect.",
            effect_certainty=ToolEffectCertainty.NOT_STARTED,
        )
        self._store.complete_with_claim(
            claim_context.tenant_id,
            claim_context.key,
            claim_context.claim,
            safe_failure,
        )

    def abandon_pre_effect_with_claim(
        self,
        *,
        claim_context: PreEffectClaimContext,
    ) -> None:
        """Release an active claim when external effect is proven NOT_STARTED."""
        self._store.abandon_pre_effect_with_claim(
            claim_context.tenant_id,
            claim_context.key,
            claim_context.claim,
        )

    def admit_external_effect_may_have_started(
        self,
        *,
        claim_context: PreEffectClaimContext,
    ) -> None:
        """Durable transition immediately before physical backend effect may start."""
        self._store.admit_external_effect_may_have_started_with_claim(
            claim_context.tenant_id,
            claim_context.key,
            claim_context.claim,
        )

    def reconcile_abandoned_pre_effect_before_retry(
        self,
        *,
        tenant_id: str,
        key: str,
        operation_identity: InvocationOperationIdentity,
        suspended_work_owner_id: str,
        suspended_work_fence: int,
    ) -> None:
        """Clear orphaned STARTED ledger rows after pre-effect process loss (W2)."""
        if not suspended_work_owner_id.strip():
            raise RuntimeError("suspended_work_owner_id is required for pre-effect recovery.")
        self._store.reconcile_abandoned_pre_effect_not_started(
            tenant_id,
            key,
            operation_identity,
            recovery_authority=PreEffectSuspendedWorkRecoveryAuthority(
                owner_id=suspended_work_owner_id,
                fence=suspended_work_fence,
            ),
        )

    def _to_coordination_result(
        self,
        *,
        state: RuntimeStateContract,
        contract: ToolContract,
        request: ToolExecutionRequest[PydanticBaseModel],
        claim_result: ClaimResult,
        tenant_id: str,
        key: str,
    ) -> PreEffectCoordinationResult:
        if claim_result.outcome == ClaimOutcome.REPLAY_COMPLETED:
            cached = claim_result.completed_result
            if cached is None:
                cached = self._store.get_completed_result(tenant_id, key)
            if cached is None:
                raise RuntimeError(
                    "Ledger inconsistency: COMPLETED without stored result.",
                )
            state.trace_event(
                component=TraceComponent.TOOLS,
                step="idempotency_cache_hit",
                level=TraceLevel.INFO,
                message=(f"Tool call deduplicated via idempotency (tool_id={contract.tool_id}, key={key})."),
            )
            return PreEffectCoordinationResult(
                outcome=ClaimOutcome.REPLAY_COMPLETED,
                replay_result=cached,
            )

        if claim_result.outcome == ClaimOutcome.BLOCKED_ACTIVE:
            if self._store.external_effect_may_have_started(tenant_id, key):
                raise InvocationUncertaintyError(
                    f"Invocation outcome uncertain for key={key}. "
                    "External effect may have started; reconciliation required.",
                )
            raise ActiveInvocationClaimError(
                f"Invocation already claimed for key={key}. Blocking concurrent execution.",
            )

        if claim_result.outcome == ClaimOutcome.UNCERTAIN:
            raise InvocationUncertaintyError(
                f"Invocation outcome uncertain for key={key}. Reconciliation required before retry.",
            )

        claim = claim_result.claim
        if claim is None:
            raise RuntimeError("Ledger inconsistency: ACQUIRED without claim.")

        return PreEffectCoordinationResult(
            outcome=ClaimOutcome.ACQUIRED,
            claim_context=PreEffectClaimContext(
                tenant_id=tenant_id,
                key=key,
                claim=claim,
            ),
        )
