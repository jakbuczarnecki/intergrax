# © Artur Czarnecki. All rights reserved.

"""Automatic rollback trigger for an ADAS activation (AHE-W6-05, architecture section 23).

The host supplies observations, thresholds and the authenticated principal. The rollback itself
still passes the control-plane authorization boundary of the promotion bridge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.runtime.adaptive.agent_design_search.promotion_bridge import (
    AgentCandidatePromotionBridge,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionOperation,
    RollbackTrigger,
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
        """Roll back on a breach; ``None`` when there is no matching signal or no breach."""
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
        return self.bridge.rollback(
            principal,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            activation_operation_id=activation_operation_id,
            trigger=trigger,
            evidence_ref=signal.evidence_ref,
        )
