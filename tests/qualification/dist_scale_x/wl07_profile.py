# © Artur Czarnecki. All rights reserved.

"""Locked WL-7 profile (DIST-SCALE-X-ENVELOPE-P6-v1), driver and fail-closed verdict."""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from tests.qualification.dist_scale_x.evidence_schema import (
    CorrectnessInvariantViolation,
    DistScaleXMetricsSnapshot,
    EvidenceDisposition,
)
from tests.qualification.dist_scale_x.wl07_monitoring import (
    LatencyWindows,
    process_handles,
    process_tree_thread_count,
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
# Locked cadences and envelope (DIST_SCALE_X_P6_ENVELOPE_RECORD.md): a configured interval above its lock,
# or an envelope below the locked duration, is a reduced run whatever the environment variables say.
LOCKED_RSS_EVERY_S = 300.0
LOCKED_QUEUE_EVERY_S = 60.0
LOCKED_LATENCY_WINDOW_S = 900.0
LOCKED_ENVELOPE_SECONDS = 14400
# A sample may be late by this factor of its interval before the gap counts as a stall (harness tolerance).
GAP_TOLERANCE_FACTOR = 1.5
# Growth is a recorded metric, not a verdict: this leading part of a run is left out of it (harness choice).
WARMUP_FRACTION = 0.1
MONITORING_SAMPLES_FILE = "wl07_monitoring_samples.json"

ENVELOPE_PROFILE_4H = "original-4h-lock"
ENVELOPE_PROFILE_1H = "amended-1h-substitute"
# Exactly two (duration, min envelope) pairs are accepted: the original lock and the recorded Operator amendment
# (DIST_SCALE_X_WL7_ENVELOPE_AMENDMENT_1H_RECORD.md). Any other pair is NOT_RUN.
ENVELOPE_PROFILES: dict[tuple[int, int], str] = {
    (14400, 14400): ENVELOPE_PROFILE_4H,
    (3600, 3600): ENVELOPE_PROFILE_1H,
}
ACCEPTED_ENVELOPE_PAIRS = ", ".join(f"({d}, {m})" for d, m in ENVELOPE_PROFILES)


def envelope_profile_for(duration_s: float, min_envelope_s: float) -> str | None:
    """The accepted envelope profile of a (duration, minimum) pair, or None (the run is then NOT_RUN)."""
    return ENVELOPE_PROFILES.get((int(duration_s), int(min_envelope_s)))


ENVELOPE_PROFILE_SECONDS: dict[str, int] = {name: pair[0] for pair, name in ENVELOPE_PROFILES.items()}


@dataclass(frozen=True)
class EnvelopeSelection:
    """What the soak entry derives from the environment pair: profile, completeness and the texts it records."""

    duration: int
    min_envelope: int
    profile: str | None

    @property
    def complete(self) -> bool:
        return self.profile is not None

    @property
    def profile_text(self) -> str:
        suffix = "; 14400 s soak NOT PROVEN (scoped 1 h substitute)" if self.profile == ENVELOPE_PROFILE_1H else ""
        return f"envelope_profile={self.profile or 'none (NOT_RUN)'}{suffix}"

    @property
    def skip_message(self) -> str:
        return (
            f"NOT RUN: (duration, min envelope) = ({self.duration}, {self.min_envelope}) is not an accepted "
            f"envelope pair; accepted pairs (DIST_SCALE_X_WL7_DURATION_SECONDS, "
            f"DIST_SCALE_X_WL7_MIN_ENVELOPE_SECONDS): {ACCEPTED_ENVELOPE_PAIRS}"
        )


def select_envelope(duration_s: float, min_envelope_s: float) -> EnvelopeSelection:
    return EnvelopeSelection(int(duration_s), int(min_envelope_s), envelope_profile_for(duration_s, min_envelope_s))


def envelope_complete_for(duration_s: float, min_envelope_s: float) -> bool:
    """Complete only for one of the two accepted pairs; a lowered or mixed pair never completes a run."""
    return envelope_profile_for(duration_s, min_envelope_s) is not None


def max_gap(times: list[float], duration_s: float) -> float:
    """Largest spacing between consecutive sample times, including start-to-first and last-to-end."""
    points = [0.0, *times, duration_s]
    return max(b - a for a, b in zip(points, points[1:], strict=False))


def invalid_cadence_arguments(
    *, duration_s: float, rss_every_s: float, queue_every_s: float, window_s: float
) -> list[str]:
    """Values rejected before a run starts: zero, negative or not finite would loop forever or never sample."""
    bad: list[str] = []
    for label, value in (
        ("duration_s", duration_s),
        ("rss_every_s", rss_every_s),
        ("queue_every_s", queue_every_s),
        ("latency_window_s", window_s),
    ):
        if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
            bad.append(f"{label}={value!r} must be a positive finite number")
    return bad


# Harness evidence floors, added by this harness. They are NOT locked thresholds: no locked duration,
# mix, interval or profile value is changed by them, they only say when a measurement counts as evidence.
# A p95 over fewer samples is the maximum or close to it.
MIN_LATENCY_SAMPLES = 100
# One p95 window with fewer samples than this has a p95 equal to its maximum.
MIN_WINDOW_LATENCY_SAMPLES = 20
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
    rss_times: list[float] = field(default_factory=list)
    thread_samples: list[int] = field(default_factory=list)
    thread_times: list[float] = field(default_factory=list)
    handle_times: list[float] = field(default_factory=list)
    queue_times: list[float] = field(default_factory=list)
    rss_unmeasured: int = 0
    handle_samples: list[float] = field(default_factory=list)
    handle_unmeasured: int = 0
    handle_scope: str = "harness process only"
    rss_every_s: float = 0.0
    queue_every_s: float = 0.0
    latency_window_s: float = 0.0
    window_sample_counts: tuple[int, ...] = ()
    queue_depth_samples: list[int] = field(default_factory=list)
    window_p95_ms: tuple[float, ...] = ()
    overall_p95_ms: float | None = None
    latency_sample_count: int = 0
    rss_scope: str = "harness process only"
    wl6_faults: int | None = None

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
    threads: Callable[[], int | None] = process_tree_thread_count,
    rss_scope: str = "harness process only",
    wl6_faults: Callable[[], int | None] | None = None,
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
    rejected = invalid_cadence_arguments(
        duration_s=duration_s, rss_every_s=rss_every_s, queue_every_s=queue_every_s, window_s=latency_window_s
    )
    if rejected:
        raise ValueError("invalid WL-7 run arguments: " + "; ".join(rejected))
    result = Wl07Result(workers=workers, drivers=drivers, rss_scope=rss_scope)
    result.rss_every_s = rss_every_s
    result.queue_every_s = queue_every_s
    result.latency_window_s = latency_window_s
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
        thread_count = threads()
        if thread_count is not None:
            result.thread_samples.append(thread_count)
            result.thread_times.append(clock() - started)
        value = rss()
        if value is None:
            result.rss_unmeasured += 1
        else:
            result.rss_samples.append(value)
            result.rss_times.append(clock() - started)
        count = handles()
        if count is None:
            result.handle_unmeasured += 1
        else:
            result.handle_samples.append(float(count))
            result.handle_times.append(clock() - started)

    def _sample_queue() -> None:
        result.queue_depth_samples.append(queue_depth())
        result.queue_times.append(clock() - started)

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
                _sample_queue()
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
    _sample_queue()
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
    _sample_queue()
    _run_negatives()
    windows.close()
    result.duration_seconds = clock() - started
    result.window_p95_ms = windows.window_p95_ms
    result.overall_p95_ms = windows.overall_p95_ms()
    result.latency_sample_count = windows.sample_count
    result.wl6_faults = wl6_faults() if wl6_faults is not None else None
    result.window_sample_counts = windows.window_sample_counts
    result.correctness_violations = tuple(sorted(violations))
    return result


def growth_summary(times: tuple[float, ...], values: tuple[float, ...], *, warmup_seconds: float) -> dict[str, float]:
    """First, last, difference and least-squares slope of the samples taken at or after the warm-up."""
    kept = [(t, float(v)) for t, v in zip(times, values, strict=True) if t >= warmup_seconds]
    if not kept:
        return {"samples": 0.0}
    summary = {
        "samples": float(len(kept)),
        "first": kept[0][1],
        "last": kept[-1][1],
        "growth": kept[-1][1] - kept[0][1],
    }
    mean_t = sum(t for t, _ in kept) / len(kept)
    mean_v = sum(v for _, v in kept) / len(kept)
    spread = sum((t - mean_t) ** 2 for t, _ in kept)
    if spread > 0:
        summary["slope_per_hour"] = sum((t - mean_t) * (v - mean_v) for t, v in kept) / spread * 3600.0
    return summary


def _monitoring_series(result: Wl07Result) -> dict[str, tuple[list[float], list]]:
    return {
        "rss_bytes": (result.rss_times, result.rss_samples),
        "handles": (result.handle_times, result.handle_samples),
        "threads": (result.thread_times, result.thread_samples),
        "queue_depth": (result.queue_times, result.queue_depth_samples),
    }


def _latency_windows_by_start(result: Wl07Result) -> tuple[list[float], list[float]]:
    """Start time and p95 of every window that had an operation."""
    starts = [i * result.latency_window_s for i, count in enumerate(result.window_sample_counts) if count]
    values = list(result.window_p95_ms)
    return starts[: len(values)], values[: len(starts)]


def growth_after_warmup(result: Wl07Result) -> dict[str, dict[str, float]]:
    warmup = result.duration_seconds * WARMUP_FRACTION
    series = {**_monitoring_series(result), "latency_p95_ms": _latency_windows_by_start(result)}
    return {
        name: growth_summary(tuple(times), tuple(values), warmup_seconds=warmup)
        for name, (times, values) in series.items()
    }


def write_monitoring_samples(manifest_path: Path, result: Wl07Result) -> Path:
    """The raw samples and their growth summary, as an evidence file next to the manifest."""
    payload = {
        "duration_seconds": result.duration_seconds,
        "warmup_seconds": result.duration_seconds * WARMUP_FRACTION,
        "rss_scope": result.rss_scope,
        "handle_scope": result.handle_scope,
        "series": {
            name: {"times_s": list(times), "values": list(values)}
            for name, (times, values) in _monitoring_series(result).items()
        },
        "latency_windows": {
            "window_seconds": result.latency_window_s,
            "p95_ms": list(result.window_p95_ms),
            "sample_counts": list(result.window_sample_counts),
        },
        "growth_after_warmup": growth_after_warmup(result),
    }
    path = manifest_path.parent / MONITORING_SAMPLES_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


def expected_samples(duration_s: float, every_s: float) -> int:
    """Samples a sampler of period ``every_s`` must have taken (start, end, one per full period)."""
    if every_s <= 0:
        return 2
    return max(2, 1 + int(duration_s // every_s))


def profile_violations(
    result: Wl07Result, *, envelope_complete: bool = False, envelope_profile: str | None = None
) -> tuple[str, ...]:
    """Every way the run is smaller than the locked profile or its signals are missing."""
    found: list[str] = []
    required = ENVELOPE_PROFILE_SECONDS.get(envelope_profile or "")
    if envelope_complete and required is not None and result.duration_seconds < required:
        found.append(
            f"envelope claimed complete for profile {envelope_profile} ({required}s) "
            f"but the measured duration is {result.duration_seconds:.0f}s"
        )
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
    for label, configured, locked in (
        ("rss/handle", result.rss_every_s, LOCKED_RSS_EVERY_S),
        ("queue depth", result.queue_every_s, LOCKED_QUEUE_EVERY_S),
        ("p95 window", result.latency_window_s, LOCKED_LATENCY_WINDOW_S),
    ):
        if configured != locked:
            found.append(f"{label} interval {configured:g}s must equal the locked {locked:g}s")
    # floors follow the locked cadences, not the configured ones, so a loosened interval cannot lower them
    rss_floor = expected_samples(result.duration_seconds, LOCKED_RSS_EVERY_S)
    if result.rss_unmeasured or len(result.rss_samples) < rss_floor:
        found.append(
            f"rss not measured: {len(result.rss_samples)} samples, {result.rss_unmeasured} unmeasured, "
            f"harness floor {rss_floor}"
        )
    if result.handle_unmeasured or len(result.handle_samples) < rss_floor:
        found.append(
            f"handles not measured: {len(result.handle_samples)} samples, {result.handle_unmeasured} unmeasured, "
            f"harness floor {rss_floor}"
        )
    for label, times, locked in (
        ("rss", result.rss_times, LOCKED_RSS_EVERY_S),
        ("handle", result.handle_times, LOCKED_RSS_EVERY_S),
        ("queue depth", result.queue_times, LOCKED_QUEUE_EVERY_S),
    ):
        limit = GAP_TOLERANCE_FACTOR * locked
        gap = max_gap(times, result.duration_seconds)
        if gap > limit:
            found.append(
                f"{label} samples have a {gap:.0f}s gap (start, between samples or end), "
                f"tolerance {limit:.0f}s = {GAP_TOLERANCE_FACTOR:g} x the locked {locked:g}s"
            )
    queue_floor = expected_samples(result.duration_seconds, LOCKED_QUEUE_EVERY_S)
    if len(result.queue_depth_samples) < queue_floor:
        found.append(f"queue depth sampled {len(result.queue_depth_samples)} times, harness floor {queue_floor}")
    if not result.window_p95_ms:
        found.append("p95 latency not sampled")
    else:
        if result.latency_sample_count < MIN_LATENCY_SAMPLES:
            found.append(f"p95 latency from {result.latency_sample_count} samples, harness floor {MIN_LATENCY_SAMPLES}")
    full_windows = int(result.duration_seconds // LOCKED_LATENCY_WINDOW_S)
    counts = result.window_sample_counts
    for index in range(max(full_windows, 1)):
        count = counts[index] if index < len(counts) else 0  # an empty window is a thin window, never dropped
        if count < MIN_WINDOW_LATENCY_SAMPLES:
            found.append(f"p95 window {index} has {count} samples, harness floor {MIN_WINDOW_LATENCY_SAMPLES}")
    wl6_slots = result.executed.get("WL-6", 0)
    if result.wl6_faults is None:
        found.append("WL-6 fault effect not measured")
    elif wl6_slots >= MIN_WL6_SLOTS_FOR_FAULT_CHECK and result.wl6_faults == 0:
        found.append(f"WL-6 {WL6_FAULT_PERCENT}% fault offered but no injected fault observed")
    if envelope_complete and wl6_slots < MIN_WL6_SLOTS_FOR_FAULT_CHECK:
        found.append(
            f"WL-6 ran {wl6_slots} slots, harness floor {MIN_WL6_SLOTS_FOR_FAULT_CHECK} for a complete envelope"
        )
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


def disposition_for(
    result: Wl07Result, *, envelope_complete: bool, envelope_profile: str | None = None
) -> EvidenceDisposition:
    if (
        result.errors
        or result.correctness_violations
        or profile_violations(result, envelope_complete=envelope_complete, envelope_profile=envelope_profile)
    ):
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
    envelope_profile: str | None = None,
) -> DistScaleXMetricsSnapshot:
    complete = (
        disposition_for(result, envelope_complete=envelope_complete, envelope_profile=envelope_profile)
        is EvidenceDisposition.PASS
    )
    extra: dict[str, float | int | str] = {
        "soak_complete_envelope": 1.0 if complete else 0.0,
        "min_envelope_seconds": float(min_envelope_seconds),
        "envelope_profile": envelope_profile or f"none (NOT_RUN: accepted pairs are {ACCEPTED_ENVELOPE_PAIRS})",
        "four_hour_soak": (
            "NOT PROVEN: scoped 1 h substitute only, 14400 s not run"
            if envelope_profile == ENVELOPE_PROFILE_1H
            else "see envelope_profile"
        ),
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
        "handle_scope": result.handle_scope,
        "evidence_floors": "harness floors, not locked thresholds: "
        f"latency>={MIN_LATENCY_SAMPLES}, window>={MIN_WINDOW_LATENCY_SAMPLES}, "
        f"wl6_slots>={MIN_WL6_SLOTS_FOR_FAULT_CHECK}",
        "queue_depth_sample_count": float(len(result.queue_depth_samples)),
    }
    if result.wl6_faults is not None:
        extra["wl6_injected_faults"] = float(result.wl6_faults)
    for key, samples in (("rss", result.rss_samples), ("handle", result.handle_samples)):
        slope = slope_per_sample(samples)
        if slope is not None:
            extra[f"{key}_slope_per_sample"] = slope
    extra["thread_sample_count"] = float(len(result.thread_samples))
    extra["growth_warmup_fraction"] = WARMUP_FRACTION
    for name, summary in growth_after_warmup(result).items():
        for field_name in ("growth", "slope_per_hour"):
            if field_name in summary:
                extra[f"{name}_{field_name}_after_warmup"] = summary[field_name]
    return DistScaleXMetricsSnapshot(
        p95_latency_ms=result.overall_p95_ms,
        max_queue_depth=result.max_queue_depth,
        extra=extra,
    )
