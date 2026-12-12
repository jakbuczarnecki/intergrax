# © Artur Czarnecki. All rights reserved.

"""Locked WL-7 profile (DIST-SCALE-X-ENVELOPE-P6-v1), driver and fail-closed verdict."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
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
DRIVERS = 4
HOT_KEY_BURST = 4
HOT_KEY_SLICE = "WL-3"
_RENDEZVOUS_TIMEOUT_S = 60.0
_SAMPLER_POLL_S = 0.05
MIX_PERCENT: dict[str, int] = {"WL-1": 40, "WL-3": 20, "WL-4": 15, "WL-6": 15, "WL-5": 10}
WL6_FAULT_PERCENT = 5
GOVERNANCE_NEGATIVES: tuple[str, ...] = ("mse_denial", "cross_tenant_queue_read")
# A p95 over fewer samples is the maximum or close to it; this is a harness floor, not a locked threshold.
MIN_LATENCY_SAMPLES = 100
# Below this many WL-6 slots a 5% offered fault may legitimately never fire.
MIN_WL6_SLOTS_FOR_FAULT_CHECK = 100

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
    drivers: int = 1
    max_slots_in_flight: int = 0
    max_hot_key_in_flight: int = 0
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
    rss_scope: str = "harness process only"
    wl6_retries: int | None = None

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
    drivers: int = DRIVERS,
    hot_key_burst: int = HOT_KEY_BURST,
    rss: Callable[[], float | None] = rss_bytes,
    handles: Callable[[], int | None] = process_handles,
    rss_scope: str = "harness process only",
    wl6_retries: Callable[[], int | None] | None = None,
    rss_every_s: float = 300.0,
    queue_every_s: float = 60.0,
    latency_window_s: float = 900.0,
    pause_s: float = 0.05,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Wl07Result:
    """Drive the mix from ``drivers`` threads; signals are sampled by a separate thread.

    A hot-key slot submits ``hot_key_burst`` identical requests released together.
    Executors and ``queue_depth`` must therefore be thread-safe.
    """
    result = Wl07Result(workers=workers, drivers=drivers, rss_scope=rss_scope)
    violations: set[CorrectnessInvariantViolation] = set()
    lock = threading.Lock()
    stop = threading.Event()
    first_slot = threading.Barrier(drivers)
    hot_in_flight: dict[str, int] = {}
    slots_in_flight = 0
    next_index = 0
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

    def _sample_signals() -> None:
        next_rss = started + rss_every_s
        next_queue = started + queue_every_s
        while not stop.wait(min(_SAMPLER_POLL_S, rss_every_s, queue_every_s)):
            now = clock()
            if now >= next_rss:
                _sample_process()
                next_rss = now + rss_every_s
            if now >= next_queue:
                result.queue_depth_samples.append(queue_depth())
                next_queue = now + queue_every_s

    def _submit_hot_key(
        executor: Callable[[int, str], SliceOutcome],
        op_index: int,
        tenant: str,
        release: threading.Barrier,
    ) -> SliceOutcome:
        with lock:
            hot_in_flight[tenant] = hot_in_flight.get(tenant, 0) + 1
            result.max_hot_key_in_flight = max(result.max_hot_key_in_flight, hot_in_flight[tenant])
        try:
            release.wait(timeout=_RENDEZVOUS_TIMEOUT_S)
            return executor(op_index, tenant)
        finally:
            with lock:
                hot_in_flight[tenant] -= 1

    def _run_slot(
        name: str,
        executor: Callable[[int, str], SliceOutcome],
        op_index: int,
        tenant: str,
        burst_pool: ThreadPoolExecutor,
    ) -> list[SliceOutcome]:
        if name != HOT_KEY_SLICE:
            return [executor(op_index, tenant)]
        release = threading.Barrier(hot_key_burst)
        pending = [
            burst_pool.submit(_submit_hot_key, executor, op_index, tenant, release) for _ in range(hot_key_burst)
        ]
        return [future.result() for future in pending]

    def _record(name: str, tenant: str, outcomes: list[SliceOutcome], before: float) -> None:
        # one slot counts once, whatever the burst size, so the locked mix shares hold
        after = clock()
        if all(outcome.skipped for outcome in outcomes):
            result.skipped += 1
        else:
            result.executed[name] = result.executed.get(name, 0) + 1
            result.tenants_seen.add(tenant)
            windows.add(now=after, latency_ms=(after - before) * 1000.0)
        for outcome in outcomes:
            violations.update(outcome.violations)
        failed = [outcome for outcome in outcomes if not outcome.ok]
        if failed:
            result.errors += 1
            if len(result.first_errors) < 5:
                result.first_errors.append(f"{name}: {failed[0].error}")

    def _drive(burst_pool: ThreadPoolExecutor) -> None:
        nonlocal next_index, slots_in_flight
        rendezvous = True
        try:
            while not stop.is_set() and (rendezvous or clock() - started < duration_s):
                with lock:
                    name = slice_for(next_index)
                    tenant = tenant_for(next_index)
                    next_index += 1
                    op_index = next_index
                    slots_in_flight += 1
                    result.max_slots_in_flight = max(result.max_slots_in_flight, slots_in_flight)
                if rendezvous:
                    # every driver holds one slot before any of them executes
                    first_slot.wait(timeout=_RENDEZVOUS_TIMEOUT_S)
                    rendezvous = False
                executor = executors.get(name)
                if executor is not None:
                    before = clock()
                    outcomes = _run_slot(name, executor, op_index, tenant, burst_pool)
                    with lock:
                        _record(name, tenant, outcomes, before)
                with lock:
                    slots_in_flight -= 1
                sleep(pause_s)
        except BaseException:
            stop.set()
            first_slot.abort()
            raise

    _sample_process()
    result.queue_depth_samples.append(queue_depth())
    _run_negatives()
    with (
        ThreadPoolExecutor(max_workers=1) as sampler_pool,
        ThreadPoolExecutor(max_workers=drivers * hot_key_burst) as burst_pool,
        ThreadPoolExecutor(max_workers=drivers) as driver_pool,
    ):
        sampler = sampler_pool.submit(_sample_signals)
        try:
            for future in [driver_pool.submit(_drive, burst_pool) for _ in range(drivers)]:
                future.result()
        finally:
            stop.set()
        sampler.result()

    _sample_process()
    result.queue_depth_samples.append(queue_depth())
    _run_negatives()
    windows.close()
    result.duration_seconds = clock() - started
    result.window_p95_ms = windows.window_p95_ms
    result.overall_p95_ms = windows.overall_p95_ms()
    result.latency_sample_count = windows.sample_count
    result.wl6_retries = wl6_retries() if wl6_retries is not None else None
    result.correctness_violations = tuple(sorted(violations))
    return result


def profile_violations(result: Wl07Result) -> tuple[str, ...]:
    """Every way the run is smaller than the locked profile or its signals are missing."""
    found: list[str] = []
    if result.workers != WORKERS:
        found.append(f"workers={result.workers}, locked {WORKERS}")
    if result.max_slots_in_flight < 2:
        found.append(f"driver concurrency not observed: max {result.max_slots_in_flight} in flight")
    if result.max_hot_key_in_flight < 2:
        found.append(f"concurrent hot-key submissions not observed: max {result.max_hot_key_in_flight}")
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
    elif result.latency_sample_count < MIN_LATENCY_SAMPLES:
        found.append(f"p95 latency from {result.latency_sample_count} samples, need {MIN_LATENCY_SAMPLES}")
    if result.executed.get("WL-6", 0) >= MIN_WL6_SLOTS_FOR_FAULT_CHECK:
        if result.wl6_retries is None:
            found.append("WL-6 fault effect not measured")
        elif result.wl6_retries == 0:
            found.append(f"WL-6 {WL6_FAULT_PERCENT}% fault offered but no retry observed")
    return tuple(found)


def blocked_reasons(*, postgresql: bool, rabbitmq: bool, celery: bool) -> tuple[str, ...]:
    """Backends the locked WL-7 needs and that are absent; any one blocks the run."""
    missing: list[str] = []
    if not postgresql:
        missing.append("PostgreSQL (MB-1/MB-4 queue and WL-5)")
    if not rabbitmq:
        missing.append("RabbitMQ broker (WL-6)")
    if not celery:
        missing.append("Celery (WL-6 workers)")
    return tuple(missing)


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


def metrics_for(
    result: Wl07Result,
    *,
    envelope_complete: bool,
    min_envelope_seconds: int,
) -> DistScaleXMetricsSnapshot:
    complete = disposition_for(result, envelope_complete=envelope_complete) is EvidenceDisposition.PASS
    extra: dict[str, float | int | str] = {
        "soak_complete_envelope": 1.0 if complete else 0.0,
        "min_envelope_seconds": float(min_envelope_seconds),
        "op_count": float(sum(result.executed.values())),
        "driver_count": float(result.drivers),
        "max_slots_in_flight": float(result.max_slots_in_flight),
        "max_hot_key_in_flight": float(result.max_hot_key_in_flight),
        "skipped_read_slots": float(result.skipped),
        "error_count": float(result.errors),
        "latency_sample_count": float(result.latency_sample_count),
        "latency_window_p95_ms": ",".join(f"{value:.2f}" for value in result.window_p95_ms),
        "rss_sample_count": float(len(result.rss_samples)),
        "rss_scope": result.rss_scope,
        "queue_depth_sample_count": float(len(result.queue_depth_samples)),
    }
    if result.wl6_retries is not None:
        extra["wl6_dispatcher_retries"] = float(result.wl6_retries)
    for key, samples in (("rss", result.rss_samples), ("handle", result.handle_samples)):
        slope = slope_per_sample(samples)
        if slope is not None:
            extra[f"{key}_slope_per_sample"] = slope
    return DistScaleXMetricsSnapshot(
        p95_latency_ms=result.overall_p95_ms,
        max_queue_depth=result.max_queue_depth,
        extra=extra,
    )
