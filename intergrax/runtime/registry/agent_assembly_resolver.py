# © Artur Czarnecki. All rights reserved.

"""Agent assembly validation at register time (Phase AS-1, AS-2)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from intergrax.contracts.agent_contract_meta import AgentContract, AgentRiskLevel
from intergrax.contracts.agent_run_enums import CognitivePattern

_AGENT_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_-]*$")


@dataclass(frozen=True, slots=True)
class AgentAssemblyValidationResult:
    """Outcome of agent contract assembly validation."""

    valid: bool
    errors: tuple[str, ...] = ()


_RISK_ORDER = (AgentRiskLevel.LOW, AgentRiskLevel.MEDIUM, AgentRiskLevel.HIGH)


def substitute_bound_errors(
    replaced: AgentContract,
    substitute: AgentContract,
    *,
    capability: str,
) -> tuple[str, ...]:
    """Why ``substitute`` may not take over from ``replaced``; empty means it may.

    A substitute declares the required capability and never has more than the agent it replaces:
    no extra tool or adapter, no higher risk level, no wider limit and no other memory scope.
    """
    errors: list[str] = []
    if capability not in substitute.capabilities:
        errors.append("capability_not_declared")
    if not set(substitute.allowed_tools) <= set(replaced.allowed_tools):
        errors.append("tools_exceed_replaced_agent")
    if not set(substitute.required_adapters) <= set(replaced.required_adapters):
        errors.append("adapters_exceed_replaced_agent")
    if _RISK_ORDER.index(substitute.risk_level) > _RISK_ORDER.index(replaced.risk_level):
        errors.append("risk_exceeds_replaced_agent")
    for name, limit, offered in (
        ("max_steps", replaced.max_steps, substitute.max_steps),
        ("max_duration_seconds", replaced.max_duration_seconds, substitute.max_duration_seconds),
        ("max_cost", replaced.max_cost, substitute.max_cost),
    ):
        if limit is not None and (offered is None or offered > limit):
            errors.append(f"{name}_exceeds_replaced_agent")
    if (substitute.memory_scope, substitute.memory_namespace_template) != (
        replaced.memory_scope,
        replaced.memory_namespace_template,
    ):
        errors.append("memory_scope_differs")
    return tuple(errors)


class AgentAssemblyError(ValueError):
    """Raised when an agent contract fails assembly validation."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors: tuple[str, ...] = tuple(errors)
        message = "; ".join(self.errors)
        super().__init__(message)


def validate_contract_metadata(contract: AgentContract) -> AgentAssemblyValidationResult:
    """Validate declarative contract metadata required for agent assembly."""
    errors: list[str] = []

    agent_id = contract.id.strip()
    if not agent_id:
        errors.append("AgentContract.id must be non-empty")
    elif not _AGENT_ID_PATTERN.match(agent_id):
        errors.append(f"AgentContract.id must match ^[a-z][a-z0-9_-]*$ (got {contract.id!r})")

    if not contract.name.strip():
        errors.append("AgentContract.name must be non-empty")

    if not contract.description.strip():
        errors.append("AgentContract.description must be non-empty")

    capabilities = [item.strip() for item in contract.capabilities if item.strip()]
    if not capabilities:
        errors.append("AgentContract.capabilities must declare at least one capability id")

    if (contract.skills or contract.extra_tools) and contract.allowed_tools:
        errors.append(
            "AgentContract.allowed_tools must be empty at author time when "
            "skills or extra_tools are declared; resolution happens in AgentRegistry.register"
        )

    if not isinstance(contract.input_schema, dict) or not contract.input_schema:
        errors.append("AgentContract.input_schema must be a non-empty object schema")

    if not isinstance(contract.output_schema, dict) or not contract.output_schema:
        errors.append("AgentContract.output_schema must be a non-empty object schema")

    validation_rules = [item.strip() for item in contract.validation_rules if item.strip()]
    if not validation_rules:
        errors.append("AgentContract.validation_rules must declare at least one rule id")

    failure_modes = [item.strip() for item in contract.failure_modes if item.strip()]
    if not failure_modes:
        errors.append("AgentContract.failure_modes must declare at least one failure mode id")

    has_budget = any(
        value is not None
        for value in (
            contract.max_steps,
            contract.max_duration_seconds,
            contract.max_cost,
        )
    )
    if not has_budget:
        errors.append(
            "AgentContract must declare at least one budget bound (max_steps, max_duration_seconds, or max_cost)"
        )

    return AgentAssemblyValidationResult(valid=not errors, errors=tuple(errors))


def validate_lifecycle_metadata(contract: AgentContract) -> AgentAssemblyValidationResult:
    """Validate lifecycle metadata consistency on AgentContract (Phase AS-2)."""
    errors: list[str] = []

    if contract.production_eligible:
        if not (contract.owner_team or "").strip():
            errors.append("production_eligible agents require owner_team")
        if not (contract.owner_contact or "").strip():
            errors.append("production_eligible agents require owner_contact")
        if not (contract.runbook_ref or "").strip():
            errors.append("production_eligible agents require runbook_ref")

    return AgentAssemblyValidationResult(valid=not errors, errors=tuple(errors))


def validate_cognitive_pattern_metadata(
    contract: AgentContract,
) -> AgentAssemblyValidationResult:
    """Validate cognitive pattern fields when declared (ACP-0b)."""
    errors: list[str] = []
    if contract.cognitive_pattern is None:
        return AgentAssemblyValidationResult(valid=True)

    if not isinstance(contract.cognitive_pattern, CognitivePattern):
        errors.append(f"AgentContract.cognitive_pattern is invalid: {contract.cognitive_pattern!r}")

    if not (contract.pattern_version or "").strip():
        errors.append("AgentContract.pattern_version is required when cognitive_pattern is set")

    if contract.cognitive_pattern == CognitivePattern.CUSTOM and not contract.pattern_config:
        errors.append("AgentContract.pattern_config must be non-empty when cognitive_pattern is custom")

    return AgentAssemblyValidationResult(valid=not errors, errors=tuple(errors))


def validate_agent_assembly(contract: AgentContract) -> AgentAssemblyValidationResult:
    """Run full agent assembly validation."""
    metadata = validate_contract_metadata(contract)
    lifecycle = validate_lifecycle_metadata(contract)
    pattern = validate_cognitive_pattern_metadata(contract)
    errors = (*metadata.errors, *lifecycle.errors, *pattern.errors)
    return AgentAssemblyValidationResult(valid=not errors, errors=errors)


def assert_agent_assembly_valid(contract: AgentContract) -> None:
    """Raise :class:`AgentAssemblyError` when assembly validation fails."""
    result = validate_agent_assembly(contract)
    if not result.valid:
        raise AgentAssemblyError(result.errors)
