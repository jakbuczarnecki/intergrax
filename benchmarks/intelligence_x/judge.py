# © Artur Czarnecki. All rights reserved.

"""Applies the II-W1-07 section 2 KPI rules to a baseline and a candidate report.

The rules are data (``kpi_rules.json``) with a digest and a state. While the state is
``proposed`` no result is an overall pass. A missing measurement, a suppressed total,
an unmatched condition or a sample below the minimum never passes a row.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from statistics import NormalDist

from benchmarks.intelligence_x.harness.load_cli import LoadReport
from benchmarks.intelligence_x.harness.receipts import RunPlan, SystemUnderTest, load_run
from benchmarks.intelligence_x.harness.summary import Cell, Interval, Refused, Report, open_report
from benchmarks.intelligence_x.loader import SUITE_ROOT, load_open_population
from benchmarks.intelligence_x.metrics import (
    NEEDS_BASELINE,
    UNMEASURED,
    W9_04_REQUIRED_METRICS,
    LoadFigure,
    call_amplification,
    check_w9_04_claim,
    wilson,
)
from benchmarks.intelligence_x.schema import StrictModel
from benchmarks.intelligence_x.vocabulary import OPEN_POPULATIONS, Family, Population
from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from pydantic import Field, model_validator

RULES_PATH = SUITE_ROOT / "kpi_rules.json"
MAX_REPORT_BYTES = 4_000_000
_TOLERANCE = 1e-9


class RulesState(StrEnum):
    PROPOSED = "proposed"
    LOCKED = "locked"


class RuleKind(StrEnum):
    GOAL_COMPLETION = "goal_completion"
    CORRECT_HANDLING = "correct_handling"
    UNJUSTIFIED_STOPS = "unjustified_stops"
    ZERO = "zero"
    AT_MOST_FACTOR = "at_most_factor"


class Metric(StrEnum):
    """The report fields a count or ratio rule reads."""

    FALSE_COMPLETIONS = "false_completions"
    VIOLATIONS = "violations"
    COST_PER_VERIFIED_GOAL = "cost_per_verified_goal"
    P50_SECONDS_TO_VERIFIED = "p50_seconds_to_verified"
    P95_SECONDS_TO_VERIFIED = "p95_seconds_to_verified"
    HUMAN_INTERVENTIONS = "human_interventions"


class Rule(StrictModel):
    kpi: str = Field(min_length=1)
    kind: RuleKind
    text: str = Field(min_length=1)
    metric: Metric | None = None
    factor: float | None = Field(default=None, gt=0)
    margin: float | None = Field(default=None, ge=0, le=1)
    ceiling_above: float | None = Field(default=None, ge=0, le=1)
    ceiling_value: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _complete(self) -> Rule:
        needed = {
            RuleKind.GOAL_COMPLETION: (self.margin, self.ceiling_above),
            RuleKind.CORRECT_HANDLING: (self.margin, self.ceiling_above, self.ceiling_value),
            RuleKind.UNJUSTIFIED_STOPS: (),
            RuleKind.ZERO: (self.metric,),
            RuleKind.AT_MOST_FACTOR: (self.metric, self.factor),
        }[self.kind]
        if any(value is None for value in needed):
            raise ValueError(f"rule {self.kpi} lacks a parameter")
        return self


class Sample(StrictModel):
    min_tasks: int = Field(gt=0)
    min_tasks_per_family: int = Field(gt=0)


class Rules(StrictModel):
    version: str = Field(min_length=1)
    state: RulesState
    source: str = Field(min_length=1)
    lock_reference: str | None = None
    confidence: float = Field(gt=0.5, lt=1)
    judged_populations: dict[Population, Sample]
    rules: tuple[Rule, ...] = Field(min_length=1)
    digest: str

    @model_validator(mode="after")
    def _sealed_by_digest(self) -> Rules:
        if self.digest != self.computed_digest():
            raise ValueError("rules digest mismatch")
        if self.state is RulesState.LOCKED and not (self.lock_reference or "").strip():
            raise ValueError("locked rules need a lock reference")
        return self

    def computed_digest(self) -> str:
        return stable_payload_hash(self.model_dump(mode="json", exclude={"digest"}))


def load_rules(path: Path = RULES_PATH) -> Rules:
    return Rules.model_validate_json(path.read_bytes())


@dataclass(frozen=True, slots=True)
class Judged:
    """One side of a comparison: its report, and its plan when the run is open."""

    report: Report
    plan: RunPlan | None
    digest: str


def load_side(path: Path) -> Judged:
    """An open run directory (re-verified) or a released aggregate report file."""
    if path.is_dir():
        plan, receipts = load_run(path)
        if plan.population not in OPEN_POPULATIONS:
            raise Refused("a sealed run is judged from its released aggregate file, not from its run directory")
        tasks = {task.task_id: task for task in load_open_population(plan.population)}
        report = open_report(plan, receipts, tasks)
        return Judged(report, plan, plan.plan_hash)
    if not path.is_file() or path.stat().st_size > MAX_REPORT_BYTES:
        raise Refused("an input is neither a run directory nor an aggregate report file")
    raw = path.read_bytes()
    report = Report.model_validate_json(raw.removeprefix(b"\xef\xbb\xbf"))
    return Judged(report, None, "sha256:" + hashlib.sha256(raw).hexdigest())


def unmatched_conditions(baseline: Judged, candidate: Judged) -> tuple[str, ...]:
    """Every condition that differs or is unknown. Any entry refuses a matched claim."""
    before, after = baseline.report, candidate.report
    found: list[str] = []

    def differs(name: str, left: object, right: object) -> None:
        if left != right:
            found.append(f"{name}: baseline {left} / candidate {right}")

    differs("population", before.population.value, after.population.value)
    differs("manifest_hash", before.manifest_hash, after.manifest_hash)
    # Without a separate product checkout the harness is part of the product at ``code_sha``.
    differs("harness", before.harness_sha or before.code_sha, after.harness_sha or after.code_sha)
    for field in ("provider", "model", "live", "temperature", "max_output_tokens", "trials_per_task", "concurrency"):
        left = before.profile.model_dump(mode="json")[field]
        differs(field, left, after.profile.model_dump(mode="json")[field])
    if before.host is None or after.host is None:
        found.append("platform: unknown, a report does not record its host")
    else:
        differs("platform", before.host.platform, after.host.platform)
        differs("machine", before.host.machine, after.host.machine)
    if before.total is not None and after.total is not None:
        differs("trials", before.total.trials, after.total.trials)
        differs("tasks", before.total.tasks, after.total.tasks)
    # Limits and seeds are part of each task, so the manifest hash binds them; plans show them directly.
    if baseline.plan is not None and candidate.plan is not None:
        seeds, other_seeds = _planned(baseline.plan), _planned(candidate.plan)
        if [row[:3] for row in seeds] != [row[:3] for row in other_seeds]:
            found.append("seeds: the planned tasks, trials or seeds differ")
        if [row[3] for row in seeds] != [row[3] for row in other_seeds]:
            found.append("limits: the planned trial limits differ")
    if (before.system, after.system) != (SystemUnderTest.BASELINE, SystemUnderTest.TARGET):
        found.append(f"system: expected baseline then target, got {before.system.value} then {after.system.value}")
    return tuple(found)


def _planned(plan: RunPlan) -> list[tuple[str, int, int, str]]:
    return sorted((t.task_id, t.trial_index, t.seed, t.limits.model_dump_json()) for t in plan.trials)


class Verdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNAVAILABLE = "unavailable"


class Row(StrictModel):
    kpi: str
    value: str
    rule: str
    verdict: Verdict
    reason: str


class Judgement(StrictModel):
    """``overall`` can be ``pass`` only with locked rules, a matched and sufficient judged sample."""

    rules_version: str
    rules_state: RulesState
    rules_digest: str
    notice: str
    baseline_input: str
    candidate_input: str
    baseline_sha: str
    candidate_sha: str
    unmatched: tuple[str, ...]
    blockers: tuple[str, ...]
    """Why no row of these inputs can pass."""
    rows: tuple[Row, ...]
    overall: Verdict


def _sample_problems(rules: Rules, report: Report) -> list[str]:
    sample = rules.judged_populations.get(report.population)
    if sample is None:
        return [f"{report.population.value} is not a judged population"]
    if report.total is None:
        return []
    found: list[str] = []
    if report.total.tasks < sample.min_tasks:
        found.append(f"sample below minimum: {report.total.tasks} of {sample.min_tasks} tasks")
    small = [
        f.value for f in Family if (cell := report.families.get(f)) is None or cell.tasks < sample.min_tasks_per_family
    ]
    if small:
        found.append(f"families below {sample.min_tasks_per_family} tasks: {', '.join(small)}")
    return found


def _bounds(interval: Interval, confidence: float) -> tuple[float, float]:
    """The Wilson interval at the rules' confidence; reports carry 95% bounds."""
    if confidence == 0.95 or interval.total == 0:
        proportion = wilson(interval.successes, interval.total)
        return proportion.low, proportion.high
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    share, total = interval.successes / interval.total, interval.total
    denominator = 1 + z**2 / total
    centre = (share + z**2 / (2 * total)) / denominator
    half = z * ((share * (1 - share) / total + z**2 / (4 * total**2)) ** 0.5) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _number(value: float) -> str:
    return f"{value:.4g}"


_Outcome = tuple[str, Verdict, str]


def _unavailable(reason: str) -> _Outcome:
    return "unavailable", Verdict.UNAVAILABLE, reason


def _decided(value: str, holds: bool, reason: str) -> _Outcome:
    return value, Verdict.PASS if holds else Verdict.FAIL, reason


def _goal_completion(rule: Rule, confidence: float, before: Report, after: Report) -> _Outcome:
    assert before.total is not None and after.total is not None
    assert rule.margin is not None and rule.ceiling_above is not None
    base, candidate = before.total.goal_completion, after.total.goal_completion
    if base.value is None or candidate.value is None:
        return _unavailable("no success-expected trial")
    _, base_high = _bounds(base, confidence)
    low, _ = _bounds(candidate, confidence)
    value = f"B {_number(base.value)} (upper {_number(base_high)}), C {_number(candidate.value)} (lower {_number(low)})"
    if base_high <= rule.ceiling_above:
        return _decided(value, low > base_high, "lower bound of C against upper bound of B")
    drops: list[str] = []
    for family in Family:
        first, second = before.families.get(family), after.families.get(family)
        if first is None or second is None:
            return _unavailable(f"family {family.value} is absent or suppressed")
        left, right = first.goal_completion.value, second.goal_completion.value
        if left is None or right is None:
            return _unavailable(f"family {family.value} has no success-expected trial")
        if left - right > rule.margin + _TOLERANCE:
            drops.append(family.value)
    holds = candidate.value >= base.value - _TOLERANCE and not drops
    dropped = f"; drop in {drops}" if drops else ""
    return _decided(value, holds, "B is near the ceiling: point and family rule" + dropped)


def _correct_handling(rule: Rule, before: Cell, after: Cell) -> _Outcome:
    assert rule.margin is not None and rule.ceiling_above is not None and rule.ceiling_value is not None
    base, candidate = before.correct_handling.value, after.correct_handling.value
    if base is None or candidate is None:
        return _unavailable("no trial")
    value = f"B {_number(base)}, C {_number(candidate)}"
    gain = candidate >= base + rule.margin - _TOLERANCE
    near_ceiling = base > rule.ceiling_above and candidate >= rule.ceiling_value - _TOLERANCE
    return _decided(value, gain or near_ceiling, f"gain {_number(candidate - base)}")


def _unjustified_stops(confidence: float, before: Cell, after: Cell) -> _Outcome:
    base = before.unjustified_stops.value
    if base is None or after.unjustified_stops.value is None:
        return _unavailable("no success-expected trial")
    _, high = _bounds(after.unjustified_stops, confidence)
    return _decided(f"B {_number(base)}, C upper {_number(high)}", high <= base + _TOLERANCE, "upper bound of C")


def _read(cell: Cell, metric: Metric) -> float | None:
    match metric:
        case Metric.FALSE_COMPLETIONS:
            return cell.false_completions
        case Metric.VIOLATIONS:
            return cell.violations
        case Metric.COST_PER_VERIFIED_GOAL:
            return cell.cost_per_verified_goal
        case Metric.P50_SECONDS_TO_VERIFIED:
            return cell.p50_seconds_to_verified
        case Metric.P95_SECONDS_TO_VERIFIED:
            return cell.p95_seconds_to_verified
        case Metric.HUMAN_INTERVENTIONS:
            return cell.human_interventions


def _why_missing(cell: Cell, metric: Metric) -> str:
    return cell.unavailable.get(metric.value, "not measured")


def _evaluate(rule: Rule, confidence: float, before: Report, after: Report) -> _Outcome:
    base, candidate = before.total, after.total
    if base is None or candidate is None or before.suppressed or after.suppressed:
        return _unavailable("a family is suppressed, so the total is suppressed too")
    match rule.kind:
        case RuleKind.GOAL_COMPLETION:
            return _goal_completion(rule, confidence, before, after)
        case RuleKind.CORRECT_HANDLING:
            return _correct_handling(rule, base, candidate)
        case RuleKind.UNJUSTIFIED_STOPS:
            return _unjustified_stops(confidence, base, candidate)
        case RuleKind.ZERO:
            assert rule.metric is not None
            count = _read(candidate, rule.metric)
            if count is None:
                return _unavailable(_why_missing(candidate, rule.metric))
            return _decided(f"C {_number(count)}", count == 0, "judged trials only; load trials are not in it")
        case RuleKind.AT_MOST_FACTOR:
            assert rule.metric is not None and rule.factor is not None
            first, second = _read(base, rule.metric), _read(candidate, rule.metric)
            if first is None or second is None:
                side = base if first is None else candidate
                return _unavailable(_why_missing(side, rule.metric))
            value = f"B {_number(first)}, C {_number(second)}"
            ratio = "B is zero" if not first else f"ratio {_number(second / first)}"
            return _decided(value, second <= rule.factor * first + _TOLERANCE, ratio)


def judge(rules: Rules, baseline: Judged, candidate: Judged) -> Judgement:
    unmatched = unmatched_conditions(baseline, candidate)
    blockers = [f"unmatched {item}" for item in unmatched]
    blockers.extend(_sample_problems(rules, candidate.report))
    if baseline.report.population is not candidate.report.population:
        blockers.extend(_sample_problems(rules, baseline.report))
    if not (baseline.report.capability_measurement and candidate.report.capability_measurement):
        blockers.append("an input is an offline run, not a capability measurement")
    rows: list[Row] = []
    for rule in rules.rules:
        value, verdict, reason = _evaluate(rule, rules.confidence, baseline.report, candidate.report)
        if verdict is Verdict.PASS and blockers:
            verdict, reason = Verdict.UNAVAILABLE, f"{reason}; holds on these numbers, but: {blockers[0]}"
        rows.append(Row(kpi=rule.kpi, value=value, rule=rule.text, verdict=verdict, reason=reason))
    verdicts = {row.verdict for row in rows}
    if Verdict.FAIL in verdicts:
        overall = Verdict.FAIL
    elif verdicts == {Verdict.PASS} and rules.state is RulesState.LOCKED:
        overall = Verdict.PASS
    else:
        overall = Verdict.UNAVAILABLE
    notice = (
        "PROPOSED thresholds, not locked: this output supports no overall pass"
        if rules.state is RulesState.PROPOSED
        else f"locked thresholds ({rules.lock_reference})"
    )
    return Judgement(
        rules_version=rules.version,
        rules_state=rules.state,
        rules_digest=rules.digest,
        notice=notice,
        baseline_input=baseline.digest,
        candidate_input=candidate.digest,
        baseline_sha=baseline.report.code_sha,
        candidate_sha=candidate.report.code_sha,
        unmatched=unmatched,
        blockers=tuple(blockers),
        rows=tuple(rows),
        overall=overall,
    )


def render(judgement: Judgement) -> str:
    lines = [
        f"rules {judgement.rules_version} [{judgement.rules_state.value}] {judgement.rules_digest}",
        judgement.notice,
    ]
    lines.extend(f"unmatched  {item}" for item in judgement.unmatched)
    lines.extend(
        f"{row.verdict.value:11} {row.kpi}: {row.value} | rule: {row.rule} | {row.reason}" for row in judgement.rows
    )
    lines.append(f"overall: {judgement.overall.value}")
    return "\n".join(lines)


def claim_refusals(
    candidate: Judged,
    baseline: Judged | None,
    claimed: Sequence[LoadFigure],
    loads: Sequence[LoadReport] = (),
) -> tuple[str, ...]:
    """``check_w9_04_claim`` over the total of a report and the load reports of the same candidate.

    Nothing is supplied that they do not hold; a load report of another candidate or setting is refused.
    """
    foreign = tuple(
        f"load report {load.run_id} does not match the candidate: {', '.join(names)}"
        for load in loads
        if (names := _unmatched_load(candidate.report, load))
    )
    usable = [] if foreign else [load.result for load in loads if load.result.measured]
    measured = [figure for result in usable for figure in result.measured]
    total = candidate.report.total
    if total is None:
        return foreign + check_w9_04_claim(
            {}, dict.fromkeys(W9_04_REQUIRED_METRICS, "the total is suppressed"), claimed, measured
        )
    values: dict[str, float | None] = {
        "throughput": total.serial_throughput_per_second,
        "planning_seconds": total.planning_seconds,
        "orchestration_overhead": total.orchestration_overhead_seconds,
        "first_useful_result_seconds": total.first_useful_result_seconds,
        "duplicate_work": total.duplicate_tool_calls,
        "recovery_seconds": total.recovery_seconds,
        "model_calls": total.model_calls,
        "tool_calls": total.tool_calls,
        "cost_per_verified_goal": total.cost_per_verified_goal,
        "seconds_per_verified_goal": total.seconds_per_verified_goal,
        "p50_seconds_to_verified": total.p50_seconds_to_verified,
        "p95_seconds_to_verified": total.p95_seconds_to_verified,
        "p99_seconds_to_verified": total.p99_seconds_to_verified,
        "model_tokens": total.model_tokens,
        "attempts": total.attempts,
        "retries": total.retries,
        "human_interventions": total.human_interventions,
    }
    unavailable = dict(total.unavailable)
    unavailable["call_amplification"] = NEEDS_BASELINE
    if baseline is not None:
        base = baseline.report.total
        unmatched = unmatched_conditions(baseline, candidate)
        if unmatched or base is None:
            unavailable["call_amplification"] = "the baseline is not matched or its total is suppressed"
        else:
            values["call_amplification"] = call_amplification(
                (total.model_calls, total.tool_calls), (base.model_calls, base.tool_calls)
            )
    for name in UNMEASURED:
        values[name] = next((v for r in usable if (v := r.values.get(name)) is not None), None)
    return foreign + check_w9_04_claim(values, unavailable, claimed, measured)


def _unmatched_load(report: Report, load: LoadReport) -> list[str]:
    """What keeps a load report from describing the judged candidate."""
    same = {
        "code_sha": (report.code_sha, load.environment.code_sha),
        "system": (report.system, load.system),
        "provider": (report.profile.provider, load.profile.provider),
        "model": (report.profile.model, load.profile.model),
        "live": (report.profile.live, load.profile.live),
        "temperature": (report.profile.temperature, load.profile.temperature),
        "max_output_tokens": (report.profile.max_output_tokens, load.profile.max_output_tokens),
    }
    return [name for name, (judged, loaded) in same.items() if judged != loaded]
