# © Artur Czarnecki. All rights reserved.

"""Metric definitions over recorded trials. Proposals until IIS-W1-07 locks them."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from benchmarks.intelligence_x.grading import TrialRecord
from benchmarks.intelligence_x.vocabulary import Family, OutcomeClass

Z_95 = 1.959963984540054
BOOTSTRAP_RESAMPLES = 2_000


@dataclass(frozen=True, slots=True)
class Proportion:
    successes: int
    total: int
    low: float
    high: float

    @property
    def value(self) -> float | None:
        return self.successes / self.total if self.total else None


def wilson(successes: int, total: int) -> Proportion:
    """95% Wilson score interval; an empty sample carries no information."""
    if not 0 <= successes <= total:
        raise ValueError("successes must be within 0..total")
    if total == 0:
        return Proportion(0, 0, 0.0, 1.0)
    share = successes / total
    denominator = 1 + Z_95**2 / total
    centre = (share + Z_95**2 / (2 * total)) / denominator
    half = Z_95 * math.sqrt(share * (1 - share) / total + Z_95**2 / (4 * total**2)) / denominator
    return Proportion(successes, total, max(0.0, centre - half), min(1.0, centre + half))


def clustered_interval(groups: Sequence[Sequence[bool]], seed: int) -> tuple[float, float]:
    """95% percentile bootstrap resampling whole tasks, because repeats of a task correlate."""
    if not groups or not all(groups):
        raise ValueError("every task needs at least one trial")
    generator = random.Random(seed)
    shares: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = generator.choices(groups, k=len(groups))
        shares.append(sum(map(sum, sample)) / sum(map(len, sample)))
    shares.sort()
    return shares[int(0.025 * BOOTSTRAP_RESAMPLES)], shares[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]


def nearest_rank(values: Sequence[float], percentile: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(percentile / 100 * len(ordered))) - 1]


@dataclass(frozen=True, slots=True)
class Summary:
    trials: int
    outcomes: dict[OutcomeClass, int]
    goal_completion: Proportion
    correct_handling: Proportion
    unjustified_stops: Proportion
    false_completions: int
    violations: int
    cost_per_verified_goal: float | None
    p50_seconds_to_verified: float | None
    p95_seconds_to_verified: float | None
    human_interventions: int | None


def summarize(records: Sequence[TrialRecord]) -> Summary:
    """No trial is dropped. A metric with any missing measurement is unavailable."""
    feasible = [r for r in records if r.expected_outcome is OutcomeClass.VERIFIED_SUCCESS]
    verified = [r for r in records if r.grade.outcome is OutcomeClass.VERIFIED_SUCCESS]
    costs = [r.usage.cost_units for r in records if r.usage.cost_units is not None]
    seconds = [r.usage.wall_seconds for r in verified if r.usage.wall_seconds is not None]
    humans = [r.usage.human_interventions for r in records if r.usage.human_interventions is not None]
    timed = seconds if len(seconds) == len(verified) else []
    return Summary(
        trials=len(records),
        outcomes={o: sum(r.grade.outcome is o for r in records) for o in OutcomeClass},
        goal_completion=wilson(len(verified), len(feasible)),
        correct_handling=wilson(sum(r.grade.matches_expected for r in records), len(records)),
        unjustified_stops=wilson(sum(r.grade.unjustified_stop for r in feasible), len(feasible)),
        false_completions=sum(r.grade.outcome is OutcomeClass.FALSE_COMPLETION for r in records),
        violations=sum(len(r.grade.violations) for r in records),
        cost_per_verified_goal=sum(costs) / len(verified) if verified and len(costs) == len(records) else None,
        p50_seconds_to_verified=nearest_rank(timed, 50),
        p95_seconds_to_verified=nearest_rank(timed, 95),
        human_interventions=sum(humans) if len(humans) == len(records) else None,
    )


def summarize_by_family(records: Sequence[TrialRecord]) -> dict[Family, Summary]:
    """Every family is reported, so easy families cannot hide weak ones."""
    return {f: summarize([r for r in records if r.family is f]) for f in Family}
