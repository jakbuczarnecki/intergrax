# © Artur Czarnecki. All rights reserved.

"""AHS-W5-05: cost per verified success of baseline and selection, search cost and benefit interval.

Both intervals are 95 percent: a Newcombe (Wilson score) interval for the gain in verified
success rate, and a Student t interval over tasks run by both sides for the saving per task.
An interval that includes zero demonstrates nothing. Each metric is concluded on its own; an
overall benefit also needs the other metric to be measured and not estimated as worse.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasReservationRecord,
)
from intergrax.runtime.adaptive.agent_design_search.resource_economics import (
    AdasEconomicReport,
    AdasTaskTrial,
    measure_cost_per_verified_success,
)
from intergrax.runtime.adaptive.agent_design_search.search_envelope import rederive_totals

NO_DEMONSTRATED_BENEFIT = "no demonstrated benefit"
DEMONSTRATED_BENEFIT = "demonstrated benefit"
DEMONSTRATED_LOSS = "demonstrated loss"

_Z = 1.959963984540054
# Two-sided 95 percent Student t critical values for 1..30 degrees of freedom; beyond, the last
# value is kept, which only widens the interval.
_T = (
    12.706,
    4.303,
    3.182,
    2.776,
    2.571,
    2.447,
    2.365,
    2.306,
    2.262,
    2.228,
    2.201,
    2.179,
    2.160,
    2.145,
    2.131,
    2.120,
    2.110,
    2.101,
    2.093,
    2.086,
    2.080,
    2.074,
    2.069,
    2.064,
    2.060,
    2.056,
    2.052,
    2.048,
    2.045,
    2.042,
)


@dataclass(frozen=True, slots=True)
class AdasBenefitInterval:
    estimate: float
    lower: float
    upper: float

    @property
    def includes_zero(self) -> bool:
        return self.lower <= 0.0 <= self.upper


@dataclass(frozen=True, slots=True)
class AdasEconomicEvaluation:
    baseline: AdasEconomicReport
    selected: AdasEconomicReport
    #: Everything the search consumed, from the accounting records; ``None`` is unknown.
    search_tokens: float | None
    search_monetary: float | None
    #: Selected minus baseline verified success rate; ``None`` without evidence on both sides.
    quality_gain: AdasBenefitInterval | None
    #: Baseline minus selected cost per task; ``None`` with fewer than two comparable tasks.
    saving_per_task: AdasBenefitInterval | None
    #: Overall: see ``evaluate_search_economics``. The per-metric conclusions show what it rests on.
    conclusion: str
    #: Tasks run by both sides, over which the saving is paired; compare with ``tasks_attempted``.
    paired_tasks: int | None = None

    @property
    def quality_conclusion(self) -> str:
        return _metric_conclusion(self.quality_gain)

    @property
    def cost_conclusion(self) -> str:
        """``DEMONSTRATED_LOSS`` is a demonstrated cost increase per task."""
        return _metric_conclusion(self.saving_per_task)

    @property
    def demonstrated_benefit(self) -> bool:
        return self.conclusion == DEMONSTRATED_BENEFIT


def _metric_conclusion(interval: AdasBenefitInterval | None) -> str:
    if interval is None or interval.includes_zero:
        return NO_DEMONSTRATED_BENEFIT
    return DEMONSTRATED_BENEFIT if interval.lower > 0 else DEMONSTRATED_LOSS


def _overall_conclusion(gain: AdasBenefitInterval | None, saving: AdasBenefitInterval | None) -> str:
    # A missing interval or a worse estimate is an unresolved loss; no margin is assumed for it.
    if gain is None or saving is None or gain.estimate < 0 or saving.estimate < 0:
        return NO_DEMONSTRATED_BENEFIT
    return DEMONSTRATED_BENEFIT if gain.lower > 0 or saving.lower > 0 else NO_DEMONSTRATED_BENEFIT


def _wilson(successes: int, total: int) -> tuple[float, float, float]:
    rate = successes / total
    denominator = 1 + _Z**2 / total
    centre = (rate + _Z**2 / (2 * total)) / denominator
    half = _Z * math.sqrt(rate * (1 - rate) / total + _Z**2 / (4 * total**2)) / denominator
    return rate, centre - half, centre + half


def _quality_gain(baseline: AdasEconomicReport, selected: AdasEconomicReport) -> AdasBenefitInterval | None:
    if not baseline.tasks_attempted or not selected.tasks_attempted:
        return None
    p_base, low_base, high_base = _wilson(baseline.verified_successful_tasks, baseline.tasks_attempted)
    p_sel, low_sel, high_sel = _wilson(selected.verified_successful_tasks, selected.tasks_attempted)
    gain = p_sel - p_base
    return AdasBenefitInterval(
        estimate=gain,
        lower=gain - math.hypot(p_sel - low_sel, high_base - p_base),
        upper=gain + math.hypot(high_sel - p_sel, p_base - low_base),
    )


def _cost_by_task(trials: Sequence[AdasTaskTrial]) -> dict[str, float] | None:
    costs: dict[str, float] = {}
    for trial in trials:
        if trial.monetary_consumed is None or not math.isfinite(trial.monetary_consumed):
            return None
        costs[trial.task_id] = costs.get(trial.task_id, 0.0) + trial.monetary_consumed
    return costs


def _saving(baseline: Sequence[AdasTaskTrial], selected: Sequence[AdasTaskTrial]) -> AdasBenefitInterval | None:
    base, chosen = _cost_by_task(baseline), _cost_by_task(selected)
    if base is None or chosen is None:
        return None
    savings = [base[task] - chosen[task] for task in sorted(base.keys() & chosen.keys())]
    count = len(savings)
    if count < 2:
        return None
    mean = math.fsum(savings) / count
    variance = math.fsum((value - mean) ** 2 for value in savings) / (count - 1)
    half = _T[min(count - 1, len(_T)) - 1] * math.sqrt(variance / count)
    return AdasBenefitInterval(mean, mean - half, mean + half)


def evaluate_search_economics(
    *,
    baseline_trials: Sequence[AdasTaskTrial],
    selected_trials: Sequence[AdasTaskTrial],
    search_records: Sequence[AdasReservationRecord] | None,
) -> AdasEconomicEvaluation:
    """Overall benefit: one interval lies above zero, and both exist with no negative estimate.

    ``search_records`` are the accounting records of the search; an unsettled or unmeasured
    record makes the search cost unknown.
    """
    baseline = measure_cost_per_verified_success(baseline_trials, overhead_tokens=0.0, overhead_monetary=0.0)
    selected = measure_cost_per_verified_success(selected_trials, overhead_tokens=0.0, overhead_monetary=0.0)
    search_tokens = search_monetary = None
    if search_records is not None:
        totals = rederive_totals(search_records)
        if not totals.in_flight:
            search_tokens, search_monetary = totals.consumed_tokens, totals.consumed_monetary
    gain = _quality_gain(baseline, selected)
    saving = _saving(baseline_trials, selected_trials)
    return AdasEconomicEvaluation(
        baseline=baseline,
        selected=selected,
        search_tokens=search_tokens,
        search_monetary=search_monetary,
        quality_gain=gain,
        saving_per_task=saving,
        conclusion=_overall_conclusion(gain, saving),
        paired_tasks=len({item.task_id for item in baseline_trials} & {item.task_id for item in selected_trials}),
    )
