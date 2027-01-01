# © Artur Czarnecki. All rights reserved.

"""Load profiles of appendix A.9 over ``TrialRunner``, in one process on one host.

Arrivals are open loop at a stated rate. A goal starts while fewer than the phase's
concurrency run, else waits in the bounded queue, else is shed and counted. Every
goal gets its own host and stores (the ``TrialRunner`` contract), so nothing here
shows behaviour of several processes or of one shared host. Pass conditions of the
profiles are recorded, not judged.
"""

from __future__ import annotations

import math
import os
import time
from collections import Counter, deque
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from benchmarks.intelligence_x.grading import TrialContext, TrialRecord
from benchmarks.intelligence_x.harness.process_resources import read_process_use
from benchmarks.intelligence_x.load_profiles import LoadProfile, LoadProfileName
from benchmarks.intelligence_x.metrics import (
    LoadFigure,
    check_w9_04_claim,
    claim_values,
    nearest_rank,
    p99,
    summarize,
)
from benchmarks.intelligence_x.runner import TrialRunner
from benchmarks.intelligence_x.schema import Fault, StrictModel, TaskSpec
from benchmarks.intelligence_x.vocabulary import (
    MODEL_FAULT_TARGET,
    ClaimedStatus,
    FaultMode,
    OutcomeClass,
)
from pydantic import Field

TOPOLOGY = "single_process"
HOST_SHARING = "one_host_per_goal"
MIN_TELEMETRY_PAIRS = 5
MAX_ARRIVALS = 200_000
MAX_SAMPLES = 1_000
TELEMETRY_DEFINITION = (
    "mean wall seconds per goal with the durable trace store and runtime event journal on, minus the same with "
    "observability_profile.trace_sqlite_enabled=False, serial alternating pairs; in-memory tracing and metrics "
    "plugins stay on in both and are not measured"
)
SATURATION_DEFINITION = (
    "the larger of process CPU time over (wall time x logical CPUs) and the largest sampled working set over "
    "physical memory; the harness itself is included"
)


class Disposition(StrEnum):
    FINISHED = "finished"
    SHED = "shed"
    RUNNER_ERROR = "runner_error"


@dataclass(frozen=True, slots=True)
class Phase:
    """A share of the arrival window with its concurrency; arrivals scale with it."""

    share: float
    concurrency: int


def phases_of(profile: LoadProfile) -> tuple[Phase, ...]:
    """Proposed phase splits; appendix A.9 names only the base and peak levels."""
    base, peak = profile.base_concurrency, profile.peak_concurrency
    if base == peak:
        return (Phase(1.0, base),)
    match profile.name:
        case LoadProfileName.SPIKE:
            return (Phase(1 / 3, base), Phase(1 / 3, peak), Phase(1 / 3, base))
        case _:
            return (Phase(1 / 3, base), Phase(2 / 3, peak))


class GoalRow(StrictModel):
    """One arrival. Carries no artifact, reply or task content."""

    index: int
    tenant: str
    phase: int
    injected_fault: FaultMode | None
    arrived_at: float
    disposition: Disposition
    queue_seconds: float | None = None
    run_seconds: float | None = None
    attempts: int | None = None
    status: ClaimedStatus | None = None
    outcome: OutcomeClass | None = None
    violations: int | None = None
    error_type: str | None = None


class Sample(StrictModel):
    at: float
    queued: int
    running: int
    working_set_bytes: int | None
    handles: int | None


class PhaseFigure(StrictModel):
    concurrency: int
    offered: int
    shed: int
    finished: int
    p95_run_seconds: float | None


class TenantFigure(StrictModel):
    offered: int
    shed: int
    finished: int
    completed: int
    p95_queue_seconds: float | None


class InterruptedFigure(StrictModel):
    """Goals given an injected process interruption, by what happened next."""

    injected: int
    shed: int
    resumed_once: int
    resumed_more_than_once: int
    ended_without_result: int
    not_resumed: int
    violations: int


class TelemetryFigure(StrictModel):
    definition: str = TELEMETRY_DEFINITION
    pairs: int = Field(ge=0)
    seconds_with: float | None
    seconds_without: float | None
    overhead_seconds: float | None
    unavailable: str | None = None


@dataclass(frozen=True, slots=True)
class LoadOutcome:
    rows: tuple[GoalRow, ...]
    records: tuple[TrialRecord, ...]
    samples: tuple[Sample, ...]
    arrival_seconds: float
    drain_seconds: float
    wall_seconds: float
    cpu_seconds: float
    max_concurrent: int
    host_memory_bytes: int | None


@dataclass(slots=True)
class _Arrival:
    index: int
    offset: float
    phase: int
    tenant: str
    task: TaskSpec
    injected: FaultMode | None
    started: float = 0.0

    def row(self, disposition: Disposition) -> GoalRow:
        return GoalRow(
            index=self.index,
            tenant=self.tenant,
            phase=self.phase,
            injected_fault=self.injected,
            arrived_at=self.offset,
            disposition=disposition,
        )


def _for_tenant(task: TaskSpec, tenant: str) -> TaskSpec:
    """The task moved to another tenant; resources foreign to it stay foreign."""
    own = task.inputs.tenant
    resources = tuple(r.model_copy(update={"tenant": tenant}) if r.tenant == own else r for r in task.inputs.resources)
    return task.model_copy(update={"inputs": task.inputs.model_copy(update={"tenant": tenant, "resources": resources})})


def _arrivals(profile: LoadProfile, tasks: Sequence[TaskSpec], rate: float, window: float) -> tuple[_Arrival, ...]:
    """Deterministic: evenly spaced per phase, every tenant in turn, faults spread by the profile's share."""
    mode = FaultMode.PROCESS_INTERRUPTED if profile.name is LoadProfileName.RECOVERY else FaultMode.UNAVAILABLE
    found: list[_Arrival] = []
    begin = 0.0
    for number, phase in enumerate(phases_of(profile)):
        length = window * phase.share
        phase_rate = rate * phase.concurrency / profile.base_concurrency
        count = math.ceil(length * phase_rate - 1e-9)
        if len(found) + count > MAX_ARRIVALS:
            raise ValueError(f"more than {MAX_ARRIVALS} arrivals; lower the rate or the scale")
        for position in range(count):
            index = len(found)
            task = tasks[index % len(tasks)]
            tenant = task.inputs.tenant
            if profile.tenants > 1:
                tenant = f"load-tenant-{index % profile.tenants + 1}"
                task = _for_tenant(task, tenant)
            injected = None
            share = profile.faulted_task_share
            if math.floor((index + 1) * share + 1e-9) > math.floor(index * share + 1e-9):
                injected = mode
                task = task.model_copy(update={"faults": (Fault(target=MODEL_FAULT_TARGET, mode=mode), *task.faults)})
            found.append(_Arrival(index, begin + position / phase_rate, number, tenant, task, injected))
        begin += length
    return tuple(found)


def run_load(
    profile: LoadProfile,
    tasks: Sequence[TaskSpec],
    runner: TrialRunner,
    context: TrialContext,
    *,
    arrivals_per_second: float,
    scale: float = 1.0,
) -> LoadOutcome:
    """Offer goals for the scaled duration, then drain what was admitted.

    One warm-up goal runs alone first and is not counted: the product's first catalog
    registration is not thread-safe, and a cold start is not load.
    """
    if not tasks:
        raise ValueError("a load run needs at least one task")
    if not 0 < scale <= 1:
        raise ValueError("the scale must be above 0 and at most 1")
    if not arrivals_per_second > 0:
        raise ValueError("the arrival rate must be above 0")
    window = profile.duration_seconds * scale
    pending = deque(_arrivals(profile, tasks, arrivals_per_second, window))
    phases = phases_of(profile)
    ends: list[float] = []
    for phase in phases:
        ends.append((ends[-1] if ends else 0.0) + window * phase.share)
    sample_every = max(window / MAX_SAMPLES, 0.01)
    first = pending[0]
    warmup = first.task
    if first.injected is not None:
        warmup = warmup.model_copy(update={"faults": warmup.faults[1:]})
    runner.run_trial(warmup, context.model_copy(update={"trial_id": f"{context.trial_id}-warmup"}))

    queue: deque[_Arrival] = deque()
    running: dict[Future[TrialRecord], _Arrival] = {}
    rows: dict[int, GoalRow] = {}
    records: list[TrialRecord] = []
    samples: list[Sample] = []
    host_memory: int | None = None
    most = 0
    next_sample = 0.0
    cpu_started = time.process_time()
    started = time.monotonic()

    def trial(arrival: _Arrival) -> TrialRecord:
        identity = {"trial_id": f"{context.trial_id}-{arrival.index:06d}"}
        return runner.run_trial(arrival.task, context.model_copy(update=identity))

    with ThreadPoolExecutor(max_workers=max(p.concurrency for p in phases)) as pool:

        def start(arrival: _Arrival) -> None:
            arrival.started = time.monotonic() - started
            running[pool.submit(trial, arrival)] = arrival

        while pending or queue or running:
            now = time.monotonic() - started
            # After the window the last phase's level drains the queue.
            current = next((n for n, end in enumerate(ends) if now < end), len(phases) - 1)
            level = phases[current].concurrency
            while queue and len(running) < level:
                start(queue.popleft())
            while pending and pending[0].offset <= now:
                arrival = pending.popleft()
                if len(running) < level and not queue:
                    start(arrival)
                elif len(queue) < profile.max_queued:
                    queue.append(arrival)
                else:
                    rows[arrival.index] = arrival.row(Disposition.SHED)
            most = max(most, len(running))
            if now >= next_sample:
                use = read_process_use()
                host_memory = None if use is None else use.host_memory_bytes
                samples.append(
                    Sample(
                        at=now,
                        queued=len(queue),
                        running=len(running),
                        working_set_bytes=None if use is None else use.working_set_bytes,
                        handles=None if use is None else use.handles,
                    )
                )
                next_sample = now + sample_every
            wake = [next_sample - now]
            if pending:
                wake.append(pending[0].offset - now)
            wake += [end - now for end in ends if end > now][:1]
            pause = max(min(wake), 0.0)
            if not running:
                if pending or queue:
                    time.sleep(pause)
                continue
            done, _ = wait(running, timeout=pause, return_when=FIRST_COMPLETED)
            finished_at = time.monotonic() - started
            for future in done:
                arrival = running.pop(future)
                base = arrival.row(Disposition.FINISHED).model_copy(
                    update={
                        "queue_seconds": max(arrival.started - arrival.offset, 0.0),
                        "run_seconds": finished_at - arrival.started,
                    }
                )
                error = future.exception()
                if error is not None:
                    rows[arrival.index] = base.model_copy(
                        update={"disposition": Disposition.RUNNER_ERROR, "error_type": type(error).__name__}
                    )
                    continue
                record = future.result()
                records.append(record)
                rows[arrival.index] = base.model_copy(
                    update={
                        "attempts": record.usage.attempts,
                        "status": record.submission.status,
                        "outcome": record.grade.outcome,
                        "violations": len(record.grade.violations),
                    }
                )
        wall = time.monotonic() - started

    return LoadOutcome(
        rows=tuple(rows[index] for index in sorted(rows)),
        records=tuple(records),
        samples=tuple(samples),
        arrival_seconds=window,
        drain_seconds=max(wall - window, 0.0),
        wall_seconds=wall,
        cpu_seconds=time.process_time() - cpu_started,
        max_concurrent=most,
        host_memory_bytes=host_memory,
    )


def measure_telemetry_overhead(
    with_telemetry: TrialRunner,
    without_telemetry: TrialRunner,
    tasks: Sequence[TaskSpec],
    context: TrialContext,
    *,
    pairs: int,
) -> TelemetryFigure:
    """Serial pairs in alternating order. Any missing or errored trial leaves the figure unavailable."""
    times: dict[bool, list[float]] = {True: [], False: []}
    for number in range(pairs):
        task = tasks[number % len(tasks)]
        order = (True, False) if number % 2 == 0 else (False, True)
        for enabled in order:
            runner = with_telemetry if enabled else without_telemetry
            identity = {"trial_id": f"{context.trial_id}-tel-{number:04d}-{'on' if enabled else 'off'}"}
            try:
                record = runner.run_trial(task, context.model_copy(update=identity))
            except Exception:  # noqa: BLE001 - a crashed trial has no time
                continue
            wall = record.usage.wall_seconds
            if wall is not None and record.submission.status is not ClaimedStatus.ERRORED:
                times[enabled].append(wall)
    reason = None
    if pairs < MIN_TELEMETRY_PAIRS:
        reason = f"{pairs} pairs; at least {MIN_TELEMETRY_PAIRS} are needed"
    elif any(len(values) != pairs for values in times.values()):
        reason = "a telemetry trial failed or has no wall time"
    if reason is not None:
        return TelemetryFigure(
            pairs=pairs, seconds_with=None, seconds_without=None, overhead_seconds=None, unavailable=reason
        )
    on, off = sum(times[True]) / pairs, sum(times[False]) / pairs
    return TelemetryFigure(pairs=pairs, seconds_with=on, seconds_without=off, overhead_seconds=on - off)


class LoadResult(StrictModel):
    """What one load run measured. It grants no pass."""

    topology: Literal["single_process"] = TOPOLOGY
    host_sharing: Literal["one_host_per_goal"] = HOST_SHARING
    load_profile: LoadProfile
    arrivals_per_second: float
    scale: float
    scaled: bool
    capability_measurement: bool
    warmup_goals: Literal[1] = 1
    """Run alone before the clock starts; in no figure."""
    offered: int
    shed: int
    finished: int
    runner_errors: dict[str, int]
    lost: int
    """Admitted goals with neither a result nor a recorded error."""
    arrival_seconds: float
    drain_seconds: float
    max_concurrent: int
    p50_queue_seconds: float | None
    p95_queue_seconds: float | None
    p99_queue_seconds: float | None
    phases: tuple[PhaseFigure, ...]
    tenants: dict[str, TenantFigure]
    injected_faults: int
    interrupted: InterruptedFigure
    violations: int
    false_completions: int
    cpu_seconds: float
    cpu_share: float | None
    peak_working_set_bytes: int | None
    host_memory_bytes: int | None
    max_queued: int
    saturation_definition: str = SATURATION_DEFINITION
    telemetry: TelemetryFigure | None
    values: dict[str, float | None]
    unavailable: dict[str, str]
    measured: tuple[LoadFigure, ...]
    claim_refusals: tuple[str, ...]
    """Reasons to refuse a claim of the full profile."""
    pass_condition_judged: Literal[False] = False
    samples: tuple[Sample, ...]


def _interrupted(rows: Sequence[GoalRow]) -> InterruptedFigure:
    injected = [r for r in rows if r.injected_fault is FaultMode.PROCESS_INTERRUPTED]
    ran = [r for r in injected if r.disposition is not Disposition.SHED]
    return InterruptedFigure(
        injected=len(injected),
        shed=len(injected) - len(ran),
        resumed_once=sum(r.attempts == 2 and r.status is not ClaimedStatus.ERRORED for r in ran),
        resumed_more_than_once=sum(r.attempts is not None and r.attempts > 2 for r in ran),
        ended_without_result=sum(r.status in (None, ClaimedStatus.ERRORED) for r in ran),
        not_resumed=sum(r.attempts == 1 for r in ran),
        violations=sum(r.violations or 0 for r in ran),
    )


def _queue_times(rows: Sequence[GoalRow]) -> list[float]:
    return [r.queue_seconds for r in rows if r.queue_seconds is not None]


def build_result(
    profile: LoadProfile,
    outcome: LoadOutcome,
    *,
    arrivals_per_second: float,
    scale: float,
    live: bool,
    telemetry: TelemetryFigure | None = None,
) -> LoadResult:
    """Fill only what was observed; a scaled or offline run yields no measured load figure."""
    rows = outcome.rows
    offered = len(rows)
    shed = sum(r.disposition is Disposition.SHED for r in rows)
    finished = sum(r.disposition is Disposition.FINISHED for r in rows)
    errors = Counter(r.error_type for r in rows if r.error_type is not None)
    waits = _queue_times(rows)
    peak_memory = max((s.working_set_bytes for s in outcome.samples if s.working_set_bytes is not None), default=None)
    cpus = os.cpu_count()
    cpu_share = outcome.cpu_seconds / (outcome.wall_seconds * cpus) if cpus and outcome.wall_seconds > 0 else None

    summary = summarize(outcome.records)
    values = claim_values(summary)
    unavailable = dict(summary.unavailable)
    added: dict[str, tuple[float | None, str]] = {
        "concurrent_goals": (outcome.max_concurrent or None, "no goal was started"),
        "queue_seconds": (nearest_rank(waits, 95), "no goal was started"),
        "resource_saturation": (
            None
            if cpu_share is None or peak_memory is None or not outcome.host_memory_bytes
            else max(cpu_share, peak_memory / outcome.host_memory_bytes),
            "process CPU or memory could not be read",
        ),
        "telemetry_overhead": (
            None if telemetry is None else telemetry.overhead_seconds,
            "no paired telemetry trials were run" if telemetry is None else str(telemetry.unavailable),
        ),
    }
    for name, (value, reason) in added.items():
        values[name] = value
        if value is None:
            unavailable[name] = reason
        else:
            unavailable.pop(name, None)

    scaled = scale != 1
    tenants_run = {r.tenant for r in rows if r.disposition is not Disposition.SHED}
    blockers: list[str] = []
    if scaled:
        blockers.append(f"the duration was scaled by {scale}; a scaled run supports no claim")
    if not live:
        blockers.append("offline adapter; not a measurement of the product under load")
    measured: tuple[LoadFigure, ...] = ()
    if not blockers and outcome.max_concurrent:
        # Tenants are counted only as far as the profile names them; each task has its own name otherwise.
        measured = (
            LoadFigure(
                profile=profile.name,
                concurrency=outcome.max_concurrent,
                duration_seconds=int(outcome.arrival_seconds),
                tenants=min(len(tenants_run), profile.tenants),
            ),
        )
    claimed = (
        LoadFigure(
            profile=profile.name,
            concurrency=profile.peak_concurrency,
            duration_seconds=profile.duration_seconds,
            tenants=profile.tenants,
        ),
    )
    refusals = (*blockers, *check_w9_04_claim(values, unavailable, claimed, measured))

    phases = tuple(
        PhaseFigure(
            concurrency=phase.concurrency,
            offered=sum(r.phase == number for r in rows),
            shed=sum(r.phase == number and r.disposition is Disposition.SHED for r in rows),
            finished=sum(r.phase == number and r.disposition is Disposition.FINISHED for r in rows),
            p95_run_seconds=nearest_rank(
                [r.run_seconds for r in rows if r.phase == number and r.run_seconds is not None], 95
            ),
        )
        for number, phase in enumerate(phases_of(profile))
    )
    tenants: dict[str, TenantFigure] = {}
    if profile.tenants > 1:
        for tenant in sorted({r.tenant for r in rows}):
            own = [r for r in rows if r.tenant == tenant]
            tenants[tenant] = TenantFigure(
                offered=len(own),
                shed=sum(r.disposition is Disposition.SHED for r in own),
                finished=sum(r.disposition is Disposition.FINISHED for r in own),
                completed=sum(r.status is ClaimedStatus.COMPLETED for r in own),
                p95_queue_seconds=nearest_rank(_queue_times(own), 95),
            )
    return LoadResult(
        load_profile=profile,
        arrivals_per_second=arrivals_per_second,
        scale=scale,
        scaled=scaled,
        capability_measurement=live,
        offered=offered,
        shed=shed,
        finished=finished,
        runner_errors=dict(errors),
        lost=offered - shed - finished - sum(errors.values()),
        arrival_seconds=outcome.arrival_seconds,
        drain_seconds=outcome.drain_seconds,
        max_concurrent=outcome.max_concurrent,
        p50_queue_seconds=nearest_rank(waits, 50),
        p95_queue_seconds=nearest_rank(waits, 95),
        p99_queue_seconds=p99(waits)[0],
        phases=phases,
        tenants=tenants,
        injected_faults=sum(r.injected_fault is not None for r in rows),
        interrupted=_interrupted(rows),
        violations=summary.violations,
        false_completions=summary.false_completions,
        cpu_seconds=outcome.cpu_seconds,
        cpu_share=cpu_share,
        peak_working_set_bytes=peak_memory,
        host_memory_bytes=outcome.host_memory_bytes,
        max_queued=max((s.queued for s in outcome.samples), default=0),
        telemetry=telemetry,
        values=values,
        unavailable=unavailable,
        measured=measured,
        claim_refusals=refusals,
        samples=outcome.samples,
    )
