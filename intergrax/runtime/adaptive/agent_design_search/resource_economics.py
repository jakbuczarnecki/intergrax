# © Artur Czarnecki. All rights reserved.

"""W5 cost per verified successful task and advisory model/tool recommendations.

Recommendations stay inside the admitted capabilities and change no configuration.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from intergrax.runtime.adaptive.agent_design_search.contracts import AgentCandidateEvaluationResult
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import is_known_amount


@dataclass(frozen=True, slots=True)
class AdasTaskTrial:
    """One executed task attempt with its canonical execution, verification and measured cost."""

    task_id: str
    execution_id: str
    model_ref: str
    tool_ids: frozenset[str]
    verification: AgentCandidateEvaluationResult | None
    tokens_consumed: float | None
    monetary_consumed: float | None

    @property
    def verified_success(self) -> bool:
        """Only a complete passing evaluation bound to this very execution counts."""
        result = self.verification
        return (
            result is not None
            and result.passed
            and result.evidence_complete
            and result.execution_ref == self.execution_id
        )


@dataclass(frozen=True, slots=True)
class AdasEconomicReport:
    tasks_attempted: int
    verified_successful_tasks: int
    total_tokens: float | None
    total_monetary: float | None
    cost_per_verified_success: float | None
    unavailable_reason: str | None
    execution_ids: tuple[str, ...]


def measure_cost_per_verified_success(
    trials: Sequence[AdasTaskTrial],
    *,
    overhead_tokens: float | None,
    overhead_monetary: float | None,
) -> AdasEconomicReport:
    """All attempts, failures and proposal/evaluation overhead are charged to the successful tasks.

    Overhead is stated explicitly (0 when there was none); any unknown amount makes the cost unknown.
    """
    execution_ids = tuple(trial.execution_id for trial in trials)
    if len(set(execution_ids)) != len(execution_ids):
        raise ValueError("duplicate execution_id would count one execution twice")

    def total(amounts: Sequence[float | None]) -> float | None:
        if not all(is_known_amount(amount) for amount in amounts):
            return None
        return sum(amount for amount in amounts if amount is not None)

    tokens = total([*(trial.tokens_consumed for trial in trials), overhead_tokens])
    monetary = total([*(trial.monetary_consumed for trial in trials), overhead_monetary])
    successes = len({trial.task_id for trial in trials if trial.verified_success})
    reason: str | None = None
    if monetary is None:
        reason = "cost_unknown"
    elif successes == 0:
        reason = "no_verified_success"
    return AdasEconomicReport(
        tasks_attempted=len({trial.task_id for trial in trials}),
        verified_successful_tasks=successes,
        total_tokens=tokens,
        total_monetary=monetary,
        cost_per_verified_success=None if reason or monetary is None else monetary / successes,
        unavailable_reason=reason,
        execution_ids=execution_ids,
    )


@dataclass(frozen=True, slots=True)
class AdasResourceRecommendation:
    """Advisory only; applying it needs the ordinary admission and promotion path."""

    model_ref: str | None
    tool_ids: frozenset[str] | None
    cost_per_verified_success: float | None
    success_rate: float | None
    evidence_execution_ids: tuple[str, ...]
    abstain_reason: str | None = None


def recommend_model_and_tools(
    trials: Sequence[AdasTaskTrial],
    *,
    admitted_models: frozenset[str],
    admitted_tools: frozenset[str],
    forbidden_tools: frozenset[str] = frozenset(),
    min_tasks: int,
    min_success_rate: float,
) -> AdasResourceRecommendation:
    """Cheapest admitted configuration, over the same tasks, that holds the success floor."""
    if min_tasks < 1 or not 0.0 < min_success_rate <= 1.0:
        raise ValueError("min_tasks must be positive and min_success_rate within (0, 1]")
    usable_tools = admitted_tools - forbidden_tools
    groups: dict[tuple[str, frozenset[str]], list[AdasTaskTrial]] = {}
    for trial in trials:
        if trial.model_ref in admitted_models and trial.tool_ids <= usable_tools:
            groups.setdefault((trial.model_ref, trial.tool_ids), []).append(trial)

    eligible = {key: items for key, items in groups.items() if len({t.task_id for t in items}) >= min_tasks}

    def abstain(reason: str) -> AdasResourceRecommendation:
        return AdasResourceRecommendation(None, None, None, None, (), reason)

    if not eligible:
        return abstain("insufficient_admitted_evidence")
    task_sets = {frozenset(t.task_id for t in items) for items in eligible.values()}
    if len(task_sets) != 1:
        return abstain("configurations_not_comparable")

    ranked: list[tuple[float, float, str, tuple[str, ...], AdasResourceRecommendation]] = []
    for (model_ref, tool_ids), items in eligible.items():
        report = measure_cost_per_verified_success(items, overhead_tokens=0.0, overhead_monetary=0.0)
        if report.cost_per_verified_success is None:
            # Unknown cost could be the cheapest or the most expensive, so nothing is ranked above it.
            if report.unavailable_reason == "cost_unknown":
                return abstain("cost_unknown")
            continue
        rate = report.verified_successful_tasks / report.tasks_attempted
        if rate < min_success_rate:
            continue
        recommendation = AdasResourceRecommendation(
            model_ref=model_ref,
            tool_ids=tool_ids,
            cost_per_verified_success=report.cost_per_verified_success,
            success_rate=rate,
            evidence_execution_ids=report.execution_ids,
        )
        ranked.append((report.cost_per_verified_success, -rate, model_ref, tuple(sorted(tool_ids)), recommendation))
    if not ranked:
        return abstain("no_configuration_meets_success_floor")
    return min(ranked, key=lambda entry: entry[:4])[4]
