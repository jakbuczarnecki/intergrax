# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Nexus RuntimeAnswer → public AgentExecutionResult adapter (Execution Engine internal)."""

from __future__ import annotations

from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.runtime_cost import tokens_to_cost_units
from intergrax.runtime.execution.agent_runtime_io import RuntimeAnswer
from intergrax.runtime.interrupts.handler import GovernanceResolution


def extract_cost_from_runtime_answer(answer: RuntimeAnswer) -> float | None:
    """Derive cost from explicit stats or LLM usage report on a RuntimeAnswer."""
    stats = answer.stats
    explicit = stats.extra.get("cost") if stats else None
    if explicit is not None:
        try:
            return float(explicit)
        except (TypeError, ValueError):
            pass

    report = answer.llm_usage_report
    if report is not None:
        return tokens_to_cost_units(report.total.total_tokens)

    if stats and stats.total_tokens is not None:
        return tokens_to_cost_units(stats.total_tokens)

    return None


def extract_duration_seconds_from_runtime_answer(answer: RuntimeAnswer) -> float | None:
    """Derive wall-clock duration in seconds from runtime stats."""
    stats = answer.stats
    if stats and stats.duration_ms is not None:
        return stats.duration_ms / 1000.0

    report = answer.llm_usage_report
    if report is not None and report.total.duration_ms:
        return report.total.duration_ms / 1000.0

    return None


def runtime_answer_to_agent_result(
    answer: RuntimeAnswer,
    *,
    agent_id: str,
    valid: bool = True,
    validation_errors: list[str] | None = None,
    governance: GovernanceResolution | None = None,
) -> AgentExecutionResult:
    """Map RuntimeAnswer to canonical AgentExecutionResult (§14)."""
    errors: list[str] = []
    status = AgentExecutionStatus.COMPLETED if valid else AgentExecutionStatus.FAILED

    if governance is not None:
        if governance.should_pause:
            status = AgentExecutionStatus.NEEDS_INPUT
            errors.append("awaiting human input")
        elif governance.should_fail:
            status = AgentExecutionStatus.FAILED
            if governance.agent_decision.reason:
                errors.append(governance.agent_decision.reason)
        if not governance.should_pause and governance.should_block_execution:
            # The blocked decision never ran, so a valid-looking answer is not a success.
            status = AgentExecutionStatus.FAILED
            errors.append(governance.policy_decision.reason or "policy_denied")

    if not valid and status == AgentExecutionStatus.COMPLETED:
        errors = list(validation_errors or ["validation failed"])
        status = AgentExecutionStatus.FAILED

    structured = dict(answer.route.extra if answer.route else {})
    if governance is not None:
        structured["governance"] = governance.model_dump()
        if governance.agent_decision.handoff is not None:
            structured["pending_handoff"] = governance.agent_decision.handoff.model_dump(mode="json")

    return AgentExecutionResult(
        agent_id=agent_id,
        run_id=answer.run_id or "",
        status=status,
        summary=answer.answer,
        structured_data=structured,
        used_tools=[t.tool_name for t in (answer.tool_calls or [])],
        errors=errors,
        cost=extract_cost_from_runtime_answer(answer),
        duration_seconds=extract_duration_seconds_from_runtime_answer(answer),
        agent_decision=governance.agent_decision if governance else None,
        human_request=governance.human_request if governance else None,
        execution_interrupt=governance.interrupt if governance else None,
        policy_rule_id=governance.policy_decision.policy_rule_id if governance else None,
        declarative_hitl_pending=(governance.declarative_hitl_pending if governance else None),
    )
