# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Cost and duration aggregation over agent execution results (neutral contracts)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

from intergrax.contracts.agent_execution_result import AgentExecutionResult


def tokens_to_cost_units(total_tokens: int) -> float:
    """Laboratory cost proxy: one cost unit per LLM token."""
    return float(max(0, int(total_tokens)))


class LlmUsage(TypedDict):
    cost: float
    total_tokens: int
    duration_ms: int
    unmeasured_executions: int


@dataclass(frozen=True)
class AggregatedExecutionMetrics:
    cost: float
    duration_ms: int
    total_tokens: int
    # Executions whose cost was never measured (cost None). ``cost`` and ``total_tokens`` sum
    # only the measured ones, so a nonzero count means they are a lower bound, not the total.
    unmeasured_executions: int = 0

    def as_llm_usage(self) -> LlmUsage:
        return {
            "cost": self.cost,
            "total_tokens": self.total_tokens,
            "duration_ms": self.duration_ms,
            "unmeasured_executions": self.unmeasured_executions,
        }


def aggregate_execution_metrics(
    executions: list[AgentExecutionResult],
) -> AggregatedExecutionMetrics:
    """Sum measured agent cost/tokens; count unmeasured ones; max duration across runs."""
    cost = sum(float(execution.cost) for execution in executions if execution.cost is not None)
    unmeasured = sum(1 for execution in executions if execution.cost is None)
    total_tokens = int(round(cost))
    duration_ms = 0
    for execution in executions:
        if execution.duration_seconds is not None:
            duration_ms = max(duration_ms, int(execution.duration_seconds * 1000))
    return AggregatedExecutionMetrics(
        cost=cost,
        duration_ms=duration_ms,
        total_tokens=total_tokens,
        unmeasured_executions=unmeasured,
    )
