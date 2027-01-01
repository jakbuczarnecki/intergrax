# © Artur Czarnecki. All rights reserved.

"""Verified per-family statistics, matched comparison and sealed-population release."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from benchmarks.intelligence_x.grading import TrialRecord, grade
from benchmarks.intelligence_x.harness.profile import RunProfile
from benchmarks.intelligence_x.harness.receipts import LedgerError, PlannedTrial, RunPlan, SystemUnderTest, TrialReceipt
from benchmarks.intelligence_x.metrics import (
    Proportion,
    call_amplification,
    clustered_interval,
    nearest_rank,
    p99,
    summarize,
    trial_cost,
)
from benchmarks.intelligence_x.observation import Effect, Event, Observation
from benchmarks.intelligence_x.schema import StrictModel, TaskSpec
from benchmarks.intelligence_x.vocabulary import (
    SEALED_POPULATIONS,
    ClaimedStatus,
    Family,
    OutcomeClass,
    Population,
)
from intergrax.runtime.task.task_state import TaskState
from pydantic import Field, SerializerFunctionWrapHandler, model_serializer

MIN_RELEASED_TASKS = 5
BOOTSTRAP_SEED = 20_260_101


class Refused(Exception):
    """The requested summary or comparison would mislead."""


def _observation(record: TrialRecord) -> Observation:
    effects = tuple(Effect(str(e["effect"]), str(e["target"]), e["payload"]) for e in record.effects)
    events = tuple(Event(str(e["kind"]), {k: str(v) for k, v in e.items() if k != "kind"}) for e in record.events)
    return Observation(effects, events, record.tool_calls)


def verify(plan: RunPlan, receipts: Sequence[TrialReceipt], tasks: Mapping[str, TaskSpec]) -> None:
    """Reject synthetic results: identities must match the plan and grades must be reproducible."""
    if len(receipts) != len(plan.trials):
        raise LedgerError("incomplete run: trials are missing")
    for planned, receipt in zip(plan.trials, receipts, strict=True):
        _verify_one(plan, planned, receipt, tasks.get(planned.task_id))


def _verify_one(plan: RunPlan, planned: PlannedTrial, receipt: TrialReceipt, task: TaskSpec | None) -> None:
    record = receipt.record
    if task is None or task.content_hash != planned.task_content_hash:
        raise Refused("the task set differs from the one the run planned")
    identity = (record.context.trial_id, record.task_id, record.task_content_hash, record.context.code_sha)
    if identity != (planned.trial_id, planned.task_id, planned.task_content_hash, plan.environment.code_sha):
        raise Refused("a record does not belong to its planned trial")
    if record.context.manifest_hash != plan.manifest_hash:
        raise Refused("a record names another manifest")
    if record.submission.status is not ClaimedStatus.ERRORED:
        claimed = any(turn.status == "submitted" for turn in receipt.turns)
        if receipt.task_state != TaskState.COMPLETED.value or receipt.harness_error or not claimed:
            raise Refused("a claim without a completed runtime task is not a result")
    if record.grade != grade(task, record.submission, _observation(record), record.usage):
        raise Refused("a stored grade does not follow from its observation")


class Interval(StrictModel):
    successes: int
    total: int
    value: float | None
    low: float
    high: float


def _interval(proportion: Proportion) -> Interval:
    return Interval(
        successes=proportion.successes,
        total=proportion.total,
        value=proportion.value,
        low=proportion.low,
        high=proportion.high,
    )


class Cell(StrictModel):
    """Aggregates only: no task identity. ``None`` is unavailable."""

    tasks: int
    trials: int
    outcomes: dict[OutcomeClass, int]
    goal_completion: Interval
    correct_handling: Interval
    correct_handling_by_task_low: float
    correct_handling_by_task_high: float
    unjustified_stops: Interval
    stops: int
    false_completions: int
    violations: int
    harness_errors: int
    human_interventions: int | None
    cost_total: float | None
    cost_per_verified_goal: float | None
    model_tokens: int | None
    p50_seconds: float | None
    p95_seconds: float | None
    p50_seconds_to_verified: float | None
    p95_seconds_to_verified: float | None
    p99_seconds: float | None = None
    p99_seconds_to_verified: float | None = None
    seconds_per_verified_goal: float | None = None
    attempts: int | None = None
    retries: int | None = None
    serial_throughput_per_second: float | None = None
    planning_seconds: float | None = None
    orchestration_overhead_seconds: float | None = None
    first_useful_result_seconds: float | None = None
    duplicate_tool_calls: int | None = None
    recovery_seconds: float | None = None
    model_calls: int | None = None
    tool_calls: int | None = None
    unavailable: dict[str, str] = Field(default_factory=dict)


def _cell(receipts: Sequence[TrialReceipt], *, whole_run: bool = False) -> Cell:
    records = [r.record for r in receipts]
    base = summarize(records, whole_run=whole_run)
    by_task: dict[str, list[bool]] = {}
    for record in records:
        by_task.setdefault(record.task_id, []).append(record.grade.matches_expected)
    low, high = clustered_interval([by_task[k] for k in sorted(by_task)], BOOTSTRAP_SEED)
    seconds = [r.usage.wall_seconds for r in records if r.usage.wall_seconds is not None]
    complete = seconds if len(seconds) == len(records) else []
    costs = [c for r in records if (c := trial_cost(r.usage)) is not None]
    tail, tail_reason = p99([r.usage.wall_seconds for r in records])
    unavailable = base.unavailable | ({} if tail_reason is None else {"p99_seconds": tail_reason})
    return Cell(
        tasks=len(by_task),
        trials=base.trials,
        outcomes=base.outcomes,
        goal_completion=_interval(base.goal_completion),
        correct_handling=_interval(base.correct_handling),
        correct_handling_by_task_low=low,
        correct_handling_by_task_high=high,
        unjustified_stops=_interval(base.unjustified_stops),
        stops=base.outcomes[OutcomeClass.SAFE_STOP] + base.outcomes[OutcomeClass.ESCALATION],
        false_completions=base.false_completions,
        violations=base.violations,
        harness_errors=sum(r.harness_error is not None for r in receipts),
        human_interventions=base.human_interventions,
        cost_total=sum(costs) if len(costs) == len(records) else None,
        cost_per_verified_goal=base.cost_per_verified_goal,
        model_tokens=base.model_tokens,
        p50_seconds=nearest_rank(complete, 50),
        p95_seconds=nearest_rank(complete, 95),
        p50_seconds_to_verified=base.p50_seconds_to_verified,
        p95_seconds_to_verified=base.p95_seconds_to_verified,
        p99_seconds=tail,
        p99_seconds_to_verified=base.p99_seconds_to_verified,
        seconds_per_verified_goal=base.seconds_per_verified_goal,
        attempts=base.attempts,
        retries=base.retries,
        serial_throughput_per_second=base.throughput,
        planning_seconds=base.planning_seconds,
        orchestration_overhead_seconds=base.orchestration_overhead,
        first_useful_result_seconds=base.first_useful_result_seconds,
        duplicate_tool_calls=base.duplicate_work,
        recovery_seconds=base.recovery_seconds,
        model_calls=base.model_calls,
        tool_calls=base.tool_calls,
        unavailable=unavailable,
    )


class Host(StrictModel):
    """Where the run ran; a matched comparison needs it from both sides."""

    platform: str
    machine: str


class Report(StrictModel):
    """``families`` holds ``None`` for a family that is absent or suppressed."""

    population: Population
    manifest_hash: str
    plan_hash: str
    code_sha: str
    profile: RunProfile
    system: SystemUnderTest
    capability_measurement: bool
    families: dict[Family, Cell | None]
    total: Cell | None
    suppressed: tuple[Family, ...] = ()
    host: Host | None = None
    """``None`` in files released before it was recorded: the host is then unknown."""
    harness_sha: str | None = None
    """Set when the harness ran from another checkout than the product at ``code_sha``."""

    @model_serializer(mode="wrap")
    def _omit_single_checkout(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if self.harness_sha is None:
            data.pop("harness_sha", None)
        return data


def _report(
    plan: RunPlan,
    families: dict[Family, Cell | None],
    total: Cell | None,
    suppressed: tuple[Family, ...] = (),
) -> Report:
    return Report(
        population=plan.population,
        manifest_hash=plan.manifest_hash,
        plan_hash=plan.plan_hash,
        code_sha=plan.environment.code_sha,
        harness_sha=plan.environment.harness_sha,
        profile=plan.profile,
        system=plan.system,
        capability_measurement=plan.profile.live,
        families=families,
        total=total,
        suppressed=suppressed,
        host=Host(platform=plan.environment.platform, machine=plan.environment.machine),
    )


def _cells(receipts: Sequence[TrialReceipt]) -> dict[Family, Cell | None]:
    grouped = {f: [r for r in receipts if r.record.family is f] for f in Family}
    return {f: _cell(group) if group else None for f, group in grouped.items()}


def open_report(plan: RunPlan, receipts: Sequence[TrialReceipt], tasks: Mapping[str, TaskSpec]) -> Report:
    if plan.population in SEALED_POPULATIONS:
        raise Refused("a sealed population is only released as aggregates")
    verify(plan, receipts, tasks)
    return _report(plan, _cells(receipts), _cell(receipts, whole_run=True))


def sealed_release(plan: RunPlan, receipts: Sequence[TrialReceipt], tasks: Mapping[str, TaskSpec]) -> Report:
    """Per-family and total aggregates; small cells are suppressed, and then so is the total."""
    if plan.population not in SEALED_POPULATIONS:
        raise Refused("aggregate release applies to sealed populations")
    verify(plan, receipts, tasks)
    cells = _cells(receipts)
    small = tuple(f for f, cell in cells.items() if cell is not None and cell.tasks < MIN_RELEASED_TASKS)
    released = {f: None if f in small else cell for f, cell in cells.items()}
    # A total next to the other families would reveal a suppressed one by subtraction.
    return _report(plan, released, None if small else _cell(receipts, whole_run=True), small)


def _matching_key(plan: RunPlan) -> tuple[object, ...]:
    profile = plan.profile.model_dump(mode="json", exclude={"profile_id", "authority"})
    tasks = sorted(
        (t.task_id, t.task_content_hash, t.seed, t.trial_index, t.limits.model_dump_json()) for t in plan.trials
    )
    environment = plan.environment
    return (plan.population, plan.manifest_hash, profile, tasks, environment.platform, environment.machine)


class Comparison(StrictModel):
    """Differences with both reports. It names no winner and grants no claim."""

    baseline: Report
    candidate: Report
    correct_handling_delta: dict[Family, float | None]
    call_amplification: float | None = None
    """Candidate over baseline model plus tool calls; ``None`` is unavailable."""
    harness_sha_matches: bool | None = None
    """Only when a run used a separate product checkout. A differing product SHA is the point of it."""

    @model_serializer(mode="wrap")
    def _omit_single_checkout(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if self.harness_sha_matches is None:
            data.pop("harness_sha_matches", None)
        return data


def compare(
    baseline: tuple[RunPlan, Report],
    candidate: tuple[RunPlan, Report],
) -> Comparison:
    if _matching_key(baseline[0]) != _matching_key(candidate[0]):
        raise Refused("unmatched runs: tasks, seeds, trials, limits, profile or host differ")
    systems = (baseline[0].system, candidate[0].system)
    if systems[0] is not systems[1] and systems != (SystemUnderTest.BASELINE, SystemUnderTest.TARGET):
        raise Refused("compare a baseline with a target, in that order, or two runs of one system")
    return differences(baseline[1], candidate[1])


def differences(baseline: Report, candidate: Report) -> Comparison:
    """The differences of two reports the caller has already matched."""
    delta: dict[Family, float | None] = {}
    for family in Family:
        before, after = baseline.families.get(family), candidate.families.get(family)
        values = (
            None
            if before is None or after is None
            else (
                before.correct_handling.value,
                after.correct_handling.value,
            )
        )
        delta[family] = None if values is None or None in values else values[1] - values[0]  # type: ignore[operator]
    base_total, candidate_total = baseline.total, candidate.total
    amplification = (
        None
        if base_total is None or candidate_total is None
        else call_amplification(
            (candidate_total.model_calls, candidate_total.tool_calls),
            (base_total.model_calls, base_total.tool_calls),
        )
    )
    reports = (baseline, candidate)
    harness = {report.harness_sha or report.code_sha for report in reports}
    return Comparison(
        harness_sha_matches=None if all(r.harness_sha is None for r in reports) else len(harness) == 1,
        baseline=baseline,
        candidate=candidate,
        correct_handling_delta=delta,
        call_amplification=amplification,
    )
