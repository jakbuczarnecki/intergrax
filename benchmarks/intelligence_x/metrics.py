# © Artur Czarnecki. All rights reserved.

"""Metric definitions over recorded trials. Proposals until IIS-W1-07 locks them."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from benchmarks.intelligence_x.grading import Observed, TrialRecord, Usage
from benchmarks.intelligence_x.load_profiles import LoadProfileName
from benchmarks.intelligence_x.vocabulary import Family, OutcomeClass

Z_95 = 1.959963984540054
BOOTSTRAP_RESAMPLES = 2_000
# Below 100 samples a nearest-rank p99 is only the maximum.
MIN_P99_SAMPLES = 100

# II-OPR-03 and II-OPR-05.11 metrics that need load runs (IIS-W8-01, DEC-07).
UNMEASURED: Mapping[str, str] = {
    "concurrent_goals": "the harness runs one trial at a time; needs a load run",
    "queue_seconds": "nothing is queued or admitted by load in a serial run; needs a load run",
    "resource_saturation": "no resource use is observed; needs a load run",
    "telemetry_overhead": "no run with and without telemetry is compared; needs a load run",
}
# Derived from ``Usage.observed``; each is unavailable when its observation is missing.
OBSERVED_METRICS = (
    "throughput",
    "planning_seconds",
    "orchestration_overhead",
    "first_useful_result_seconds",
    "duplicate_work",
    "recovery_seconds",
    "model_calls",
    "tool_calls",
)
NOT_OBSERVED = "a receipt carries no operational observation"
NEEDS_BASELINE = "a ratio to the calls of a matched baseline run; none supplied"
COUNTED_METRICS = ("attempts", "retries", "human_interventions")
W9_04_REQUIRED_METRICS: tuple[str, ...] = (
    "cost_per_verified_goal",
    "seconds_per_verified_goal",
    "p50_seconds_to_verified",
    "p95_seconds_to_verified",
    "p99_seconds_to_verified",
    "model_tokens",
    *COUNTED_METRICS,
    *OBSERVED_METRICS,
    "call_amplification",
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
    throughput: float | None
    """Trials per second of the serial run; not a load capacity."""
    planning_seconds: float | None
    orchestration_overhead: float | None
    first_useful_result_seconds: float | None
    duplicate_work: int | None
    recovery_seconds: float | None
    model_calls: int | None
    tool_calls: int | None
    unavailable: dict[str, str]


def _count(value: float | None) -> int | None:
    return None if value is None else int(value)


def trial_cost(usage: Usage) -> float | None:
    if usage.cost_units is not None:
        return usage.cost_units
    return None if usage.observed is None else usage.observed.priced_cost


@dataclass(frozen=True, slots=True)
class _Operations:
    values: dict[str, float | None]
    reasons: dict[str, str]


def _operations(records: Sequence[TrialRecord], *, whole_run: bool) -> _Operations:
    values: dict[str, float | None] = dict.fromkeys(OBSERVED_METRICS)
    observed: list[Observed] = [r.usage.observed for r in records if r.usage.observed is not None]
    if not records or len(observed) != len(records):
        return _Operations(values, dict.fromkeys(OBSERVED_METRICS, NOT_OBSERVED))
    reasons: dict[str, str] = {}
    values["model_calls"] = sum(o.model_calls for o in observed)
    values["tool_calls"] = sum(o.tool_calls for o in observed)
    values["duplicate_work"] = sum(o.duplicate_tool_calls for o in observed)

    span = max(o.finished_at for o in observed) - min(o.started_at for o in observed)
    if not whole_run:
        reasons["throughput"] = "stated for the whole serial run only"
    elif span <= 0:
        reasons["throughput"] = "the run span is below the clock resolution"
    else:
        values["throughput"] = len(observed) / span

    if any(o.product_model_calls for o in observed):
        values["planning_seconds"] = sum(o.product_model_seconds for o in observed)
    else:
        reasons["planning_seconds"] = "no planning model request was observed"

    overheads = [
        r.usage.wall_seconds - o.model_seconds - o.tool_seconds
        for r, o in zip(records, observed, strict=True)
        if r.usage.wall_seconds is not None
    ]
    if len(overheads) == len(records):
        values["orchestration_overhead"] = sum(overheads)
    else:
        reasons["orchestration_overhead"] = "a trial has no wall time"

    verified = [o for r, o in zip(records, observed, strict=True) if r.grade.outcome is OutcomeClass.VERIFIED_SUCCESS]
    firsts = [
        o.first_submission_seconds for o in verified if o.submissions == 1 and o.first_submission_seconds is not None
    ]
    if verified and len(firsts) == len(verified):
        values["first_useful_result_seconds"] = nearest_rank(firsts, 50)
    else:
        reasons["first_useful_result_seconds"] = (
            "no verified goal, or a verified trial has several submissions and the useful one is not identified"
        )

    recovered = sum(o.faults_recovered for o in observed)
    lost = sum(o.faults_unrecovered for o in observed)
    if lost:
        reasons["recovery_seconds"] = f"{lost} faults were never recovered from"
    elif not recovered:
        reasons["recovery_seconds"] = "no fault or interruption was observed"
    else:
        values["recovery_seconds"] = sum(o.recovery_seconds for o in observed) / recovered
    return _Operations(values, reasons)


def call_amplification(
    candidate: tuple[int | None, int | None], baseline: tuple[int | None, int | None]
) -> float | None:
    """Model plus tool calls of the candidate over those of the baseline on matched trials."""
    model, tool = candidate
    base_model, base_tool = baseline
    if model is None or tool is None or base_model is None or base_tool is None or not base_model + base_tool:
        return None
    return (model + tool) / (base_model + base_tool)


def summarize(records: Sequence[TrialRecord], *, whole_run: bool = True) -> Summary:
    """No trial is dropped. A metric with any missing measurement is unavailable.

    Cost and time per verified goal charge every trial, failed ones and their attempts included.
    """
    feasible = [r for r in records if r.expected_outcome is OutcomeClass.VERIFIED_SUCCESS]
    verified = [r for r in records if r.grade.outcome is OutcomeClass.VERIFIED_SUCCESS]
    costs = [c for r in records if (c := trial_cost(r.usage)) is not None]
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
    unavailable = dict(UNMEASURED) | {"call_amplification": NEEDS_BASELINE}
    for name, value in values.items():
        if value is None:
            unavailable[name] = "no verified goal or a measurement is missing"
    operations = _operations(records, whole_run=whole_run)
    unavailable |= operations.reasons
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
        throughput=operations.values["throughput"],
        planning_seconds=operations.values["planning_seconds"],
        orchestration_overhead=operations.values["orchestration_overhead"],
        first_useful_result_seconds=operations.values["first_useful_result_seconds"],
        duplicate_work=_count(operations.values["duplicate_work"]),
        recovery_seconds=operations.values["recovery_seconds"],
        model_calls=_count(operations.values["model_calls"]),
        tool_calls=_count(operations.values["tool_calls"]),
        unavailable=unavailable,
    )


def summarize_by_family(records: Sequence[TrialRecord]) -> dict[Family, Summary]:
    """Every family is reported, so easy families cannot hide weak ones."""
    return {f: summarize([r for r in records if r.family is f], whole_run=False) for f in Family}


@dataclass(frozen=True, slots=True)
class LoadFigure:
    """One load level, either claimed or actually measured."""

    profile: LoadProfileName
    concurrency: int
    duration_seconds: int
    tenants: int


def claim_values(summary: Summary, baseline: Summary | None = None) -> dict[str, float | None]:
    """The W9-04 metrics a summary can supply; the unmeasured ones stay absent.

    ``baseline`` must cover the matched trials; without it there is no call amplification.
    """
    amplification = None
    if baseline is not None and baseline.trials == summary.trials:
        amplification = call_amplification(
            (summary.model_calls, summary.tool_calls), (baseline.model_calls, baseline.tool_calls)
        )
    return {
        "throughput": summary.throughput,
        "planning_seconds": summary.planning_seconds,
        "orchestration_overhead": summary.orchestration_overhead,
        "first_useful_result_seconds": summary.first_useful_result_seconds,
        "duplicate_work": summary.duplicate_work,
        "recovery_seconds": summary.recovery_seconds,
        "model_calls": summary.model_calls,
        "tool_calls": summary.tool_calls,
        "call_amplification": amplification,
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
