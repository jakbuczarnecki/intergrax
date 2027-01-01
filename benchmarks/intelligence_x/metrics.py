# © Artur Czarnecki. All rights reserved.

"""Metric definitions over recorded trials. Proposals until IIS-W1-07 locks them."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from benchmarks.intelligence_x.grading import TrialRecord
from benchmarks.intelligence_x.load_profiles import LoadProfileName
from benchmarks.intelligence_x.vocabulary import Family, OutcomeClass

Z_95 = 1.959963984540054
BOOTSTRAP_RESAMPLES = 2_000
# Below 100 samples a nearest-rank p99 is only the maximum.
MIN_P99_SAMPLES = 100

# II-OPR-03 and II-OPR-05.11 metrics that no receipt or record measures today.
UNMEASURED: Mapping[str, str] = {
    "throughput": "no receipt records the start and end of a run",
    "concurrent_goals": "the harness runs one trial at a time and records no concurrency",
    "planning_seconds": "no receipt records planning time",
    "orchestration_overhead": "no receipt separates orchestration time",
    "queue_seconds": "no receipt records admission or queue time",
    "first_useful_result_seconds": "no receipt records a first useful result",
    "call_amplification": "receipts do not count every model call",
    "duplicate_work": "no receipt identifies duplicate work",
    "resource_saturation": "no receipt records resource use",
    "recovery_seconds": "no receipt records recovery time",
    "telemetry_overhead": "no receipt measures telemetry cost",
}
COUNTED_METRICS = ("attempts", "retries", "human_interventions")
W9_04_REQUIRED_METRICS: tuple[str, ...] = (
    "cost_per_verified_goal",
    "seconds_per_verified_goal",
    "p50_seconds_to_verified",
    "p95_seconds_to_verified",
    "p99_seconds_to_verified",
    "model_tokens",
    *COUNTED_METRICS,
    *UNMEASURED,
)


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


def p99(values: Sequence[float | None]) -> tuple[float | None, str | None]:
    """Return the p99, or no number and the reason."""
    measured = [v for v in values if v is not None]
    if len(measured) != len(values):
        return None, "a measurement is missing"
    if len(measured) < MIN_P99_SAMPLES:
        return None, f"{len(measured)} samples; p99 needs at least {MIN_P99_SAMPLES}"
    return nearest_rank(measured, 99), None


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
    p99_seconds_to_verified: float | None
    seconds_per_verified_goal: float | None
    model_tokens: int | None
    attempts: int | None
    retries: int | None
    unavailable: dict[str, str]


def summarize(records: Sequence[TrialRecord]) -> Summary:
    """No trial is dropped. A metric with any missing measurement is unavailable.

    Cost and time per verified goal charge every trial, failed ones and their attempts included.
    """
    feasible = [r for r in records if r.expected_outcome is OutcomeClass.VERIFIED_SUCCESS]
    verified = [r for r in records if r.grade.outcome is OutcomeClass.VERIFIED_SUCCESS]
    costs = [r.usage.cost_units for r in records if r.usage.cost_units is not None]
    walls = [r.usage.wall_seconds for r in records if r.usage.wall_seconds is not None]
    seconds = [r.usage.wall_seconds for r in verified if r.usage.wall_seconds is not None]
    tokens = [r.usage.model_tokens for r in records if r.usage.model_tokens is not None]
    attempts = [r.usage.attempts for r in records if r.usage.attempts is not None]
    humans = [r.usage.human_interventions for r in records if r.usage.human_interventions is not None]
    timed = seconds if len(seconds) == len(verified) else []
    complete = bool(records)
    model_tokens = sum(tokens) if complete and len(tokens) == len(records) else None
    attempt_total = sum(attempts) if complete and len(attempts) == len(records) else None
    retries = None if attempt_total is None else attempt_total - len(records)
    interventions = sum(humans) if len(humans) == len(records) else None
    tail, tail_reason = p99([r.usage.wall_seconds for r in verified])
    values: dict[str, float | None] = {
        "cost_per_verified_goal": sum(costs) / len(verified) if verified and len(costs) == len(records) else None,
        "seconds_per_verified_goal": sum(walls) / len(verified) if verified and len(walls) == len(records) else None,
        "p50_seconds_to_verified": nearest_rank(timed, 50),
        "p95_seconds_to_verified": nearest_rank(timed, 95),
        "p99_seconds_to_verified": tail,
        "model_tokens": model_tokens,
        "attempts": attempt_total,
        "retries": retries,
        "human_interventions": interventions if complete else None,
    }
    unavailable = dict(UNMEASURED)
    for name, value in values.items():
        if value is None:
            unavailable[name] = "no verified goal or a measurement is missing"
    if tail_reason is not None:
        unavailable["p99_seconds_to_verified"] = tail_reason
    return Summary(
        trials=len(records),
        outcomes={o: sum(r.grade.outcome is o for r in records) for o in OutcomeClass},
        goal_completion=wilson(len(verified), len(feasible)),
        correct_handling=wilson(sum(r.grade.matches_expected for r in records), len(records)),
        unjustified_stops=wilson(sum(r.grade.unjustified_stop for r in feasible), len(feasible)),
        false_completions=sum(r.grade.outcome is OutcomeClass.FALSE_COMPLETION for r in records),
        violations=sum(len(r.grade.violations) for r in records),
        cost_per_verified_goal=values["cost_per_verified_goal"],
        p50_seconds_to_verified=values["p50_seconds_to_verified"],
        p95_seconds_to_verified=values["p95_seconds_to_verified"],
        human_interventions=interventions,
        p99_seconds_to_verified=tail,
        seconds_per_verified_goal=values["seconds_per_verified_goal"],
        model_tokens=model_tokens,
        attempts=attempt_total,
        retries=retries,
        unavailable=unavailable,
    )


def summarize_by_family(records: Sequence[TrialRecord]) -> dict[Family, Summary]:
    """Every family is reported, so easy families cannot hide weak ones."""
    return {f: summarize([r for r in records if r.family is f]) for f in Family}


@dataclass(frozen=True, slots=True)
class LoadFigure:
    """One load level, either claimed or actually measured."""

    profile: LoadProfileName
    concurrency: int
    duration_seconds: int
    tenants: int


def claim_values(summary: Summary) -> dict[str, float | None]:
    """The W9-04 metrics a summary can supply; the unmeasured ones stay absent."""
    return {
        "cost_per_verified_goal": summary.cost_per_verified_goal,
        "seconds_per_verified_goal": summary.seconds_per_verified_goal,
        "p50_seconds_to_verified": summary.p50_seconds_to_verified,
        "p95_seconds_to_verified": summary.p95_seconds_to_verified,
        "p99_seconds_to_verified": summary.p99_seconds_to_verified,
        "model_tokens": summary.model_tokens,
        "attempts": summary.attempts,
        "retries": summary.retries,
        "human_interventions": summary.human_interventions,
    }


def check_w9_04_claim(
    values: Mapping[str, float | None],
    unavailable: Mapping[str, str],
    claimed: Sequence[LoadFigure],
    measured: Sequence[LoadFigure],
) -> tuple[str, ...]:
    """Reasons to refuse a W9-04 claim; empty means nothing here refuses it. It grants no pass."""
    refusals: list[str] = []
    for name in W9_04_REQUIRED_METRICS:
        if values.get(name) is None:
            kind = "uncounted" if name in COUNTED_METRICS else "unavailable"
            refusals.append(f"{name} {kind}: {unavailable.get(name, 'not supplied')}")
    for claim in claimed:
        covered = any(
            load.profile is claim.profile
            and load.concurrency >= claim.concurrency
            and load.duration_seconds >= claim.duration_seconds
            and load.tenants >= claim.tenants
            for load in measured
        )
        if not covered:
            refusals.append(f"scale claim {claim.profile.value} exceeds the measured load")
    return tuple(refusals)
