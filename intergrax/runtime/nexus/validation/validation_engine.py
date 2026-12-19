# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.agent_execution_validation import (
    CapabilityValidator,
    apply_agent_validation_rule,
    frozen_capability_validators,
    validate_agent_execution,
)
from intergrax.contracts.validation import ValidationResult


class NexusValidationEngine:
    """
    Nexus-level validation on AgentExecutionResult (§29, Phase B.4).
    """

    def __init__(
        self,
        *,
        capability_validators: dict[str, CapabilityValidator] | None = None,
    ) -> None:
        self._capability_validators = capability_validators or {}

    def validate(
        self,
        execution: AgentExecutionResult,
        *,
        contract: AgentContract,
        capability: str | None = None,
        plan_criteria: list[str] | None = None,
    ) -> ValidationResult:
        criteria_tuple = tuple(plan_criteria or ())
        capability_registry = (
            frozen_capability_validators(self._capability_validators) if self._capability_validators else None
        )
        return validate_agent_execution(
            execution,
            contract=contract,
            capability=capability,
            plan_criteria=criteria_tuple,
            capability_validators=capability_registry,
        )

    @staticmethod
    def _apply_rule(rule: str, execution: AgentExecutionResult) -> str | None:
        return apply_agent_validation_rule(rule, execution)
