# © Artur Czarnecki. All rights reserved.

"""Per-run execution budget limits (platform-neutral · TOOL-ENG / UE-8)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class BudgetEnforcementMode(Enum):
    """Defines how runtime reacts when a budget is exceeded."""

    ABORT = "abort"
    HITL = "hitl"


@dataclass(frozen=True)
class RunBudget:
    """
    Hard limits applied per run_id.
    All limits are optional; None means 'no limit'.
    """

    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None

    max_llm_calls: int | None = None
    max_tool_calls: int | None = None

    max_rag_invocations: int | None = None
    max_websearch_invocations: int | None = None

    max_wall_time_seconds: float | None = None

    max_planner_iterations: int | None = None
    max_replans: int | None = None

    # Spend limit in millionths of the price table currency; an unknown price is refused under it.
    max_cost_micros: int | None = None

    def validate(self) -> None:
        for name, value in self.__dict__.items():
            if value is None:
                continue
            if value < 0:
                raise ValueError(f"{name} must be >= 0")


@dataclass(frozen=True)
class BudgetPolicy:
    """Defines what runtime should do when a budget is exceeded."""

    enforcement_mode: BudgetEnforcementMode
    hitl_reason: str | None = None
