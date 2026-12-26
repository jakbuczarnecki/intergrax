# © Artur Czarnecki. All rights reserved.

"""Automatic rollback trigger for an ADAS activation (AHE-W6-05, architecture section 23).

The host supplies observations, thresholds and the authenticated principal. The rollback itself
still passes the control-plane authorization boundary of the promotion bridge.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.runtime.adaptive.agent_design_search.promotion_bridge import (
    AgentCandidatePromotionBridge,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    AgentCandidatePromotionRequest,
    PromotionConflictError,
    PromotionOperation,
    PromotionOperationState,
    PromotionStage,
    RollbackTrigger,
)
from intergrax.runtime.adaptive.verification_loop import VerificationLoop
from intergrax.runtime.adaptive.verification_models import (
    VerificationCheckId,
    VerificationContext,
    VerificationResult,
    VerificationTarget,
)


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class RollbackThresholds(_Frozen):
    """No defaults: the limits are the operator's decision."""

    min_utility: float
    max_regression_rate: float = Field(ge=0.0, le=1.0)
    max_cost: float = Field(ge=0.0)


class ActivationHealthSignal(_Frozen):
    """One verification window of an activation. ``None`` means not measured."""

    tenant_id: str
    workspace_id: str
    activation_operation_id: str
    evidence_ref: str = Field(min_length=1)
    utility: float | None = None
    regression_rate: float | None = None
    cost: float | None = None
    adversarial_failure: bool = False
    operator_rejection: bool = False
    policy_violation: bool = False
    production_incident: bool = False


class ActivationHealthPort(Protocol):
    def signal_for(
        self, *, tenant_id: str, workspace_id: str, activation_operation_id: str
    ) -> ActivationHealthSignal | None: ...


def rollback_trigger_for(signal: ActivationHealthSignal, limits: RollbackThresholds) -> RollbackTrigger | None:
    checks = (
        (signal.adversarial_failure, RollbackTrigger.ADVERSARIAL_FAILURE),
        (signal.policy_violation, RollbackTrigger.POLICY_VIOLATION),
        (signal.production_incident, RollbackTrigger.PRODUCTION_INCIDENT),
        (signal.operator_rejection, RollbackTrigger.OPERATOR_REJECTION),
        (
            signal.regression_rate is not None and signal.regression_rate > limits.max_regression_rate,
            RollbackTrigger.REGRESSION_ABOVE_THRESHOLD,
        ),
        (
            signal.utility is not None and signal.utility < limits.min_utility,
            RollbackTrigger.UTILITY_BELOW_THRESHOLD,
        ),
        (
            signal.cost is not None and signal.cost > limits.max_cost,
            RollbackTrigger.COST_ABOVE_BUDGET,
        ),
    )
    return next((trigger for breached, trigger in checks if breached), None)


@dataclass(frozen=True)
class AdasRollbackMonitor:
    bridge: AgentCandidatePromotionBridge
    health: ActivationHealthPort
    thresholds: RollbackThresholds

    def check(
        self,
        principal: RequestIdentity,
        *,
        tenant_id: str,
        workspace_id: str,
        activation_operation_id: str,
    ) -> PromotionOperation | None:
        """Abort a canary or roll back an activation on a breach.

        ``None`` when there is no matching signal or no breach.
        """
        signal = self.health.signal_for(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            activation_operation_id=activation_operation_id,
        )
        if signal is None:
            return None
        bound = (signal.tenant_id, signal.workspace_id, signal.activation_operation_id)
        if bound != (tenant_id, workspace_id, activation_operation_id):
            return None
        trigger = rollback_trigger_for(signal, self.thresholds)
        if trigger is None:
            return None
        operation = self.bridge.journal.get(activation_operation_id, tenant_id=tenant_id, workspace_id=workspace_id)
        if operation is not None and operation.request.stage is PromotionStage.CANARY:
            return self.bridge.abort_canary(
                principal,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                canary_operation_id=activation_operation_id,
                trigger=trigger,
                evidence_ref=signal.evidence_ref,
            )
        return self.bridge.rollback(
            principal,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            activation_operation_id=activation_operation_id,
            trigger=trigger,
            evidence_ref=signal.evidence_ref,
        )


_CHECK_TRIGGERS = (
    (VerificationCheckId.SECURITY_ADVERSARIAL, RollbackTrigger.ADVERSARIAL_FAILURE),
    (VerificationCheckId.REGRESSION_RATE, RollbackTrigger.REGRESSION_ABOVE_THRESHOLD),
    (VerificationCheckId.EVAL_REGISTRY, RollbackTrigger.REGRESSION_ABOVE_THRESHOLD),
    (VerificationCheckId.COST_BUDGET, RollbackTrigger.COST_ABOVE_BUDGET),
    (VerificationCheckId.UTILITY_TREND, RollbackTrigger.UTILITY_BELOW_THRESHOLD),
)


def _trigger_of(result: VerificationResult) -> RollbackTrigger:
    failed = {item.check_id for item in result.checks if not item.passed}
    return next(trigger for check_id, trigger in _CHECK_TRIGGERS if check_id in failed)


@dataclass(frozen=True)
class AdasActivationVerifier:
    """Post-activation verification with the AHI verification loop (AHS-W6-05).

    ``rollback_window`` is declared by the operator and counts from the recorded activation. The
    journal is the only state: after a restart ``verify`` is run again, and a rollback that was
    already decided is finished with its recorded trigger and evidence. Every decided result is
    recorded in the journal; a pending one is not, so ``unverified_activations`` still names it.
    """

    bridge: AgentCandidatePromotionBridge
    loop: VerificationLoop
    rollback_window: timedelta

    def activate_and_verify(
        self,
        principal: RequestIdentity,
        request: AgentCandidatePromotionRequest,
        *,
        context: VerificationContext,
        approval_reference: str = "",
        prior_operations: dict[PromotionStage, str] | None = None,
    ) -> tuple[PromotionOperation, VerificationResult]:
        """Activate a candidate through the bridge and verify it at once.

        Right after activation the result is normally ``pending``: run ``verify`` with the returned
        operation id, or ``resume_verifications``, once the activated configuration has signals.
        """
        if request.stage is not PromotionStage.PRODUCTION:
            raise PromotionConflictError("only a production activation is verified")
        activation = self.bridge.promote(
            principal,
            request,
            approval_reference=approval_reference,
            prior_operations=prior_operations,
        )
        result = self.verify(
            principal,
            tenant_id=request.tenant_id,
            workspace_id=request.workspace_id,
            activation_operation_id=activation.operation_id,
            context=context,
        )
        return activation, result

    def verify(
        self,
        principal: RequestIdentity,
        *,
        tenant_id: str,
        workspace_id: str,
        activation_operation_id: str,
        context: VerificationContext,
        now: datetime | None = None,
    ) -> VerificationResult:
        scope = {"tenant_id": tenant_id, "workspace_id": workspace_id}
        activation = self.bridge.journal.get(activation_operation_id, **scope)
        if (
            activation is None
            or activation.request.stage is not PromotionStage.PRODUCTION
            or activation.rollback_of is not None
        ):
            raise PromotionConflictError("no activation operation in this scope")
        request = activation.request
        target = VerificationTarget(
            tenant_id=tenant_id,
            task_class=request.task_class,
            artifact_type=request.artifact_type,
            candidate_version_id=request.target_version_id,
            loop_id=activation_operation_id,
        )

        def restore(trigger: RollbackTrigger, evidence_ref: str) -> None:
            self.bridge.rollback(
                principal,
                **scope,
                activation_operation_id=activation_operation_id,
                trigger=trigger,
                evidence_ref=evidence_ref,
            )

        decided = self.bridge.rollback_record(activation_operation_id, **scope)
        if decided is not None:
            if decided.state is not PromotionOperationState.COMMITTED:
                assert decided.rollback_trigger is not None and decided.rollback_evidence_ref is not None
                restore(decided.rollback_trigger, decided.rollback_evidence_ref)
            self.bridge.journal.record_verification(activation_operation_id, **scope, passed=False)
            return VerificationResult(target=target, passed=False, rolled_back=True)
        result = self.loop.verify_activation(
            target,
            context=context,
            workspace_id=workspace_id,
            activated_at=activation.recorded_at,
            rollback_window=self.rollback_window,
            rollback=lambda result: restore(_trigger_of(result), f"verification:{activation_operation_id}"),
            now=now,
        )
        if not result.pending:
            self.bridge.journal.record_verification(activation_operation_id, **scope, passed=result.passed)
        return result
