# © Artur Czarnecki. All rights reserved.

"""Locked WL-7 profile (DIST-SCALE-X-ENVELOPE-P6-v1), driver and fail-closed verdict."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from tests.qualification.dist_scale_x.evidence_schema import (
    CorrectnessInvariantViolation,
    DistScaleXMetricsSnapshot,
    EvidenceDisposition,
)
from tests.qualification.dist_scale_x.wl07_monitoring import (
    LatencyWindows,
    process_handles,
    rss_bytes,
    slope_per_sample,
)

TENANTS: tuple[str, ...] = ("tenant-a", "tenant-b", "tenant-c")
WORKERS = 2
MIX_PERCENT: dict[str, int] = {"WL-1": 40, "WL-3": 20, "WL-4": 15, "WL-6": 15, "WL-5": 10}
WL6_FAULT_PERCENT = 5
GOVERNANCE_NEGATIVES: tuple[str, ...] = ("mse_denial", "cross_tenant_queue_read")

_CYCLE = 20
# One 20-slot cycle holds the mix exactly (8/4/3/3/2), spread so no slice runs as a block.
_SCHEDULE: tuple[str, ...] = (
    "WL-1",
    "WL-3",
    "WL-4",
    "WL-1",
    "WL-6",
    "WL-1",
    "WL-3",
    "WL-5",
    "WL-1",
    "WL-4",
    "WL-1",
    "WL-3",
    "WL-6",
    "WL-1",
    "WL-5",
    "WL-1",
    "WL-3",
    "WL-4",
    "WL-1",
    "WL-6",
)


def slice_for(op_index: int) -> str:
    return _SCHEDULE[op_index % _CYCLE]


def tenant_for(op_index: int) -> str:
    # 3 tenants against a 20-slot cycle: coprime, so every slice meets every tenant.
    return TENANTS[op_index % len(TENANTS)]


@dataclass(frozen=True, slots=True)
class SliceOutcome:
    ok: bool
    violations: tuple[CorrectnessInvariantViolation, ...] = ()
    skipped: bool = False
    error: str | None = None


@dataclass(slots=True)
class Wl07Result:
    workers: int
    duration_seconds: float = 0.0
    executed: dict[str, int] = field(default_factory=dict)
    skipped: int = 0
    errors: int = 0
    first_errors: list[str] = field(default_factory=list)
    tenants_seen: set[str] = field(default_factory=set)
    negatives_run: set[str] = field(default_factory=set)
    correctness_violations: tuple[CorrectnessInvariantViolation, ...] = ()
    rss_samples: list[float] = field(default_factory=list)
    rss_unmeasured: int = 0
    handle_samples: list[float] = field(default_factory=list)
    queue_depth_samples: list[int] = field(default_factory=list)
    window_p95_ms: tuple[float, ...] = ()
    overall_p95_ms: float | None = None
    latency_sample_count: int = 0

    @property
    def max_queue_depth(self) -> int | None:
        return max(self.queue_depth_samples) if self.queue_depth_samples else None


def run_wl07_soak(
    *,
    executors: Mapping[str, Callable[[int, str], SliceOutcome]],
    negatives: Mapping[str, Callable[[], bool]],
    queue_depth: Callable[[], int],
    duration_s: float,
    workers: int,
    rss: Callable[[], float | None] = rss_bytes,
    handles: Callable[[], int | None] = process_handles,
    rss_every_s: float = 300.0,
    queue_every_s: float = 60.0,
    latency_window_s: float = 900.0,
    pause_s: float = 0.05,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Wl07Result:
    result = Wl07Result(workers=workers)
    violations: set[CorrectnessInvariantViolation] = set()
    started = clock()
    windows = LatencyWindows(window_seconds=latency_window_s, started_at=started)

    def _sample_process() -> None:
        value = rss()
        if value is None:
            result.rss_unmeasured += 1
        else:
            result.rss_samples.append(value)
        count = handles()
        if count is not None:
            result.handle_samples.append(float(count))

    def _run_negatives() -> None:
        for name, holds in negatives.items():
            result.negatives_run.add(name)
            if not holds():
                violations.add(CorrectnessInvariantViolation.GOVERNANCE_BYPASS)

    _sample_process()
    result.queue_depth_samples.append(queue_depth())
    _run_negatives()
    next_rss = started + rss_every_s
    next_queue = started + queue_every_s
    op_index = 0
    while clock() - started < duration_s:
        name = slice_for(op_index)
        tenant = tenant_for(op_index)
        executor = executors.get(name)
        op_index += 1
        if executor is not None:
            before = clock()
            outcome = executor(op_index, tenant)
            after = clock()
            if outcome.skipped:
                result.skipped += 1
            else:
                result.executed[name] = result.executed.get(name, 0) + 1
                result.tenants_seen.add(tenant)
                windows.add(now=after, latency_ms=(after - before) * 1000.0)
            violations.update(outcome.violations)
            if not outcome.ok:
                result.errors += 1
                if len(result.first_errors) < 5:
                    result.first_errors.append(f"{name}: {outcome.error}")
        now = clock()
        if now >= next_rss:
            _sample_process()
            next_rss = now + rss_every_s
        if now >= next_queue:
            result.queue_depth_samples.append(queue_depth())
            next_queue = now + queue_every_s
        sleep(pause_s)

    _sample_process()
    result.queue_depth_samples.append(queue_depth())
    _run_negatives()
    windows.close()
    result.duration_seconds = clock() - started
    result.window_p95_ms = windows.window_p95_ms
    result.overall_p95_ms = windows.overall_p95_ms()
    result.latency_sample_count = windows.sample_count
    result.correctness_violations = tuple(sorted(violations))
    return result


def profile_violations(result: Wl07Result) -> tuple[str, ...]:
    """Every way the run is smaller than the locked profile or its signals are missing."""
    found: list[str] = []
    if result.workers != WORKERS:
        found.append(f"workers={result.workers}, locked {WORKERS}")
    for name in MIX_PERCENT:
        if not result.executed.get(name):
            found.append(f"slice {name} not executed")
    total = sum(result.executed.values())
    if total >= _CYCLE * 5:
        for name, percent in MIX_PERCENT.items():
            share = 100.0 * result.executed.get(name, 0) / total
            # read slots that write nothing are not counted, hence the tolerance
            if abs(share - percent) > 3.0:
                found.append(f"slice {name} share {share:.1f}%, locked {percent}%")
    if set(TENANTS) - result.tenants_seen:
        found.append(f"tenants seen {sorted(result.tenants_seen)}, locked {len(TENANTS)}")
    for name in GOVERNANCE_NEGATIVES:
        if name not in result.negatives_run:
            found.append(f"governance negative {name} not run")
    if result.rss_unmeasured or len(result.rss_samples) < 2:
        found.append("rss not measured")
    if not result.handle_samples:
        found.append("handles not measured")
    if not result.queue_depth_samples:
        found.append("queue depth not sampled")
    if not result.window_p95_ms:
        found.append("p95 latency not sampled")
    return tuple(found)


def disposition_for(result: Wl07Result, *, envelope_complete: bool) -> EvidenceDisposition:
    if result.errors or result.correctness_violations or profile_violations(result):
        return EvidenceDisposition.FAIL
    if not envelope_complete:
        return EvidenceDisposition.NOT_RUN
    return EvidenceDisposition.PASS


def fault_description_for(result: Wl07Result) -> str:
    executed = ", ".join(f"{name}={count}" for name, count in sorted(result.executed.items()))
    return (
        f"executed ops: {executed or 'none'}; WL-6 offered handler fault "
        f"{WL6_FAULT_PERCENT}%; governance negatives: {', '.join(sorted(result.negatives_run)) or 'none'}"
    )


def metrics_for(result: Wl07Result) -> DistScaleXMetricsSnapshot:
    extra: dict[str, float | int | str] = {
        "op_count": float(sum(result.executed.values())),
        "skipped_read_slots": float(result.skipped),
        "error_count": float(result.errors),
        "latency_sample_count": float(result.latency_sample_count),
        "latency_window_p95_ms": ",".join(f"{value:.2f}" for value in result.window_p95_ms),
        "rss_sample_count": float(len(result.rss_samples)),
        "rss_scope": "harness process only",
        "queue_depth_sample_count": float(len(result.queue_depth_samples)),
    }
    for key, samples in (("rss", result.rss_samples), ("handle", result.handle_samples)):
        slope = slope_per_sample(samples)
        if slope is not None:
            extra[f"{key}_slope_per_sample"] = slope
    return DistScaleXMetricsSnapshot(
        p95_latency_ms=result.overall_p95_ms,
        max_queue_depth=result.max_queue_depth,
        extra=extra,
    )
