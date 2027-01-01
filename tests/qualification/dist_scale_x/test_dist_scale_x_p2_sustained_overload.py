# © Artur Czarnecki. All rights reserved.

"""Supplementary DIST-SCALE-X P2 dim C run: a durable queue that stays overloaded.

Not the locked step: ``test_p2_dim_c_backpressure_bounded_overload_step`` and its thresholds are unchanged.
The locked step offers 1.5x a rate measured by a closed loop with at most two tasks in flight. This test
offers 1.5x the rate two workers complete while a backlog is waiting for them.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict

import pytest
from intergrax.integrations.providers.document_store.postgresql.bundle import (
    create_postgresql_document_store,
)
from intergrax.queueing.contracts.task_queue import TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
from intergrax.queueing.providers.document_store.document_store_task_queue import _PARTITION_PREFIX
from testing_support.uca6c_r6_r5_9_r4_postgresql_durable_document_store import (
    drop_postgresql_document_schema,
)
from tests.qualification.dist_scale_x._p2_support import (
    LOCK_ENV_DEFINITION,
    OVERLOAD_STEP_SECONDS,
    code_sha,
    new_run_id,
    require_p2_infra,
    resolve_pg_dsn,
    write_p2_manifest,
)
from tests.qualification.dist_scale_x.evidence_manifest import manifest_path_for_run
from tests.qualification.dist_scale_x.evidence_schema import (
    DistScaleXEvidenceRecord,
    DistScaleXMetricsSnapshot,
    EvidenceDisposition,
)
from tests.qualification.dist_scale_x.p2_dim_c_overload import (
    assert_overload_acceptance,
    run_rate_controlled_overload_step,
)
from tests.qualification.dist_scale_x.p2_task_load import (
    P2_TASK_PAYLOAD_BYTES,
    pending_task_count,
    rate_from_counts,
)
from tests.qualification.dist_scale_x.test_dist_scale_x_p2_l3_l4_qualification import (
    _REPO_ROOT,
    _TASK_NAME,
    _assert_workers_alive,
    _spawn_ds_workers,
    _terminate_all,
)

pytestmark = [pytest.mark.qualification]

_CAPACITY_TENANT = "tenant-capacity"
_OVERLOAD_TENANT = "tenant-a"
# 60 tasks per second for the whole window; a faster pair of workers empties it and the run says so.
_CAPACITY_BACKLOG = 3600
_CAPACITY_WARMUP_SECONDS = 10.0
_CAPACITY_WINDOW_SECONDS = 60.0
_CAPACITY_SAMPLE_SECONDS = 2.0
_CAPACITY_DRAIN_LIMIT_SECONDS = 900.0
# Workers must not leave while the harness reads statuses between phases.
_WORKER_STOP_IDLE_SECONDS = 600.0

# Margins, fixed before the physical run. At 1.5x the measured capacity one task in three of the offered
# total is expected to be waiting when offering stops. The floor is half of that, one in six: it still holds
# when the offered rate sits at the low edge of the 12 % band (1.32x) and the capacity under offer is 10 %
# above the measured one (1.2x leaves 1/6 waiting).
_END_BACKLOG_FLOOR = 1.0 / 6.0
# A backlog that grows evenly to that floor rises by 5/12 of it between the centres of the first and the
# middle sixth of the step, and again between the middle and the last sixth.
_SLICE_RISE_FLOOR = _END_BACKLOG_FLOOR * 5.0 / 12.0


def slice_means(depth_samples: Sequence[int]) -> tuple[float, float, float]:
    """Mean depth of the first, the centred and the last sixth of the samples."""
    n = len(depth_samples)
    if n < 12:
        raise ValueError("too few depth samples to slice")
    parts = (
        depth_samples[: n // 6],
        depth_samples[5 * n // 12 : 7 * n // 12],
        depth_samples[5 * n // 6 :],
    )
    first, middle, last = (sum(part) / len(part) for part in parts)
    return first, middle, last


def sustained_overload_violations(
    *,
    depth_samples: Sequence[int],
    submitted: int,
    depth_after_drain: int,
    drain_seconds: float,
    drain_limit_seconds: float,
) -> list[str]:
    """What keeps a run from showing a sustained overload followed by a full drain."""
    first, middle, last = slice_means(depth_samples)
    rise = _SLICE_RISE_FLOOR * submitted
    violations: list[str] = []
    if middle - first < rise:
        violations.append(f"backlog did not grow from the first to the middle sixth: {first:.1f} -> {middle:.1f}")
    if last - middle < rise:
        violations.append(f"backlog did not grow from the middle to the last sixth: {middle:.1f} -> {last:.1f}")
    if depth_samples[-1] < _END_BACKLOG_FLOOR * submitted:
        violations.append(
            f"offered total does not exceed completed total by the margin: waiting={depth_samples[-1]} "
            f"of submitted={submitted}"
        )
    if depth_after_drain != 0:
        violations.append(f"queue did not drain: depth={depth_after_drain}")
    if drain_seconds > drain_limit_seconds:
        violations.append(f"drain took {drain_seconds:.1f}s, limit {drain_limit_seconds:.1f}s")
    return violations


def _evaluate(depth_samples: list[int], *, depth_after_drain: int = 0) -> list[str]:
    return sustained_overload_violations(
        depth_samples=depth_samples,
        submitted=726,
        depth_after_drain=depth_after_drain,
        drain_seconds=30.0,
        drain_limit_seconds=180.0,
    )


@pytest.mark.unit
def test_growing_backlog_is_a_sustained_overload() -> None:
    assert _evaluate([int(242 * i / 359) for i in range(360)]) == []


@pytest.mark.unit
def test_plateau_of_part_5_is_not_a_sustained_overload() -> None:
    # mean depth per sixth as recorded in part 5
    plateau = [depth for depth in (7, 15, 31, 30, 28, 30) for _ in range(60)]
    violations = _evaluate(plateau)
    assert any("middle to the last sixth" in v for v in violations)
    assert any("offered total" in v for v in violations)


@pytest.mark.unit
def test_queue_that_never_drains_fails() -> None:
    growing = [int(242 * i / 359) for i in range(360)]
    assert _evaluate(growing, depth_after_drain=5) == ["queue did not drain: depth=5"]


def _wait_for_empty(
    queue: DocumentStoreTaskQueue,
    tenant_id: str,
    workers: list,
    *,
    limit_s: float,
    pause_s: float,
) -> tuple[int, float]:
    """Poll until the tenant queue is empty or the limit passes; the last depth and the time it was read."""
    deadline = time.monotonic() + limit_s
    while True:
        _assert_workers_alive(workers)
        depth = pending_task_count(queue, tenant_id)
        now = time.monotonic()
        if depth == 0 or now >= deadline:
            return depth, now
        time.sleep(pause_s)


def _saturated_capacity(queue: DocumentStoreTaskQueue, workers: list) -> dict[str, float]:
    """Tasks per second the workers complete while a backlog waits for them; nothing is offered meanwhile."""
    time.sleep(_CAPACITY_WARMUP_SECONDS)

    def sample() -> tuple[float, int]:
        _assert_workers_alive(workers)
        before = time.monotonic()
        depth = pending_task_count(queue, _CAPACITY_TENANT)
        return (before + time.monotonic()) / 2.0, depth

    samples = [sample()]
    while samples[-1][0] - samples[0][0] < _CAPACITY_WINDOW_SECONDS:
        time.sleep(_CAPACITY_SAMPLE_SECONDS)
        samples.append(sample())
    (started, depth_started), (ended, depth_ended) = samples[0], samples[-1]
    assert min(depth for _, depth in samples) > 0, "backlog reached zero inside the window: not a capacity"
    return {
        "capacity_per_sec": (depth_started - depth_ended) / (ended - started),
        "window_seconds": ended - started,
        "depth_at_window_start": float(depth_started),
        "depth_at_window_end": float(depth_ended),
    }


def _task_rows(queue: DocumentStoreTaskQueue, tenant_id: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    cursor: str | None = None
    while True:
        page = queue.document_store.query(f"{_PARTITION_PREFIX}:{tenant_id}", limit=1000, cursor=cursor)
        rows.extend(doc.data for doc in page.documents if "task_name" in doc.data)
        cursor = page.next_cursor
        if cursor is None:
            return rows


def _dump(run_id: str, name: str, data: object) -> None:
    """Figures kept beside the manifest as soon as they exist, so that a red run still has them."""
    target = manifest_path_for_run(_REPO_ROOT, run_id).parent / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(name, json.dumps({k: v for k, v in dict(data).items() if k != "depth_samples"}))


@pytest.mark.integration
@pytest.mark.network
def test_p2_dim_c_supplementary_sustained_overload() -> None:
    require_p2_infra()
    run_id = new_run_id("dim-c-overload")
    dsn = resolve_pg_dsn()
    schema = f"dist_scale_x_p2_so_{uuid.uuid4().hex}"
    workers: list = []
    try:
        store = create_postgresql_document_store(tenant_schema=schema, dsn=dsn)
        queue = DocumentStoreTaskQueue(store)
        for index in range(_CAPACITY_BACKLOG):
            queue.enqueue(
                TaskRequest(
                    tenant_id=_CAPACITY_TENANT,
                    run_id=f"backlog-{index}",
                    task_name=_TASK_NAME,
                    payload=b"x" * P2_TASK_PAYLOAD_BYTES,
                )
            )
        workers = _spawn_ds_workers(dsn=dsn, schema=schema, count=2, stop_idle_s=_WORKER_STOP_IDLE_SECONDS)
        capacity = _saturated_capacity(queue, workers)
        _dump(run_id, "capacity.json", capacity)
        assert capacity["capacity_per_sec"] > 0.0
        left, _ = _wait_for_empty(queue, _CAPACITY_TENANT, workers, limit_s=_CAPACITY_DRAIN_LIMIT_SECONDS, pause_s=2.0)
        assert left == 0, f"capacity backlog did not drain: depth={left}"

        offering_started = time.monotonic()
        overload = run_rate_controlled_overload_step(
            queue,
            sustainable_completed_per_sec=capacity["capacity_per_sec"],
            duration_s=float(OVERLOAD_STEP_SECONDS),
            task_name=_TASK_NAME,
            tenant_id=_OVERLOAD_TENANT,
        )
        _assert_workers_alive(workers)
        offering_ended = offering_started + overload.offering_elapsed_seconds
        # Twice the time the workers need for everything offered, had none of it been completed during the step.
        drain_limit = 2.0 * overload.submitted / capacity["capacity_per_sec"]
        depth_after_drain, drained_at = _wait_for_empty(
            queue,
            _OVERLOAD_TENANT,
            workers,
            limit_s=max(0.0, offering_ended + drain_limit - time.monotonic()),
            pause_s=0.5,
        )
        overload.depth_after_drain = depth_after_drain
        # An upper bound: the step reads every task status before the harness looks at the queue again.
        drain_seconds = drained_at - offering_ended
        rows = _task_rows(queue, _OVERLOAD_TENANT)
        statuses = [queue.get_status(handle) for handle in overload.handles]
        _assert_workers_alive(workers)
        observed = {
            **{k: v for k, v in asdict(overload).items() if k != "handles"},
            "drain_seconds": drain_seconds,
            "drain_limit_seconds": drain_limit,
            "task_rows": len(rows),
            "succeeded": sum(status is TaskStatus.SUCCEEDED for status in statuses),
            "failed": sum(status is TaskStatus.FAILED for status in statuses),
            "rows_claimed_once": sum(row.get("attempts") == 1 for row in rows),
            "slice_means": slice_means(overload.depth_samples),
        }
        _dump(run_id, "overload_accounting.json", observed)
    finally:
        _terminate_all(workers)
        drop_postgresql_document_schema(schema, dsn=dsn)

    assert_overload_acceptance(overload)
    violations = sustained_overload_violations(
        depth_samples=overload.depth_samples,
        submitted=overload.submitted,
        depth_after_drain=overload.depth_after_drain,
        drain_seconds=drain_seconds,
        drain_limit_seconds=drain_limit,
    )
    assert violations == []
    assert observed["task_rows"] == overload.submitted, "task lost or duplicated"
    assert observed["succeeded"] == overload.submitted, "not every submitted task succeeded"
    assert observed["rows_claimed_once"] == overload.submitted, "a task was claimed more than once"

    first, middle, last = observed["slice_means"]
    record = DistScaleXEvidenceRecord(
        record_id=f"{run_id}-supplementary-sustained-overload",
        code_sha=code_sha(),
        topology_description=(
            "SUPPLEMENTARY sustained overload, not the locked dim C step: N=2 DocumentStoreTaskWorker OS "
            f"processes + PostgreSQL DocumentStore; saturated_capacity={capacity['capacity_per_sec']:.3f}/s; "
            f"target_offered={overload.target_offered_per_sec:.3f}/s; "
            f"actual_offered={overload.actual_offered_per_sec:.3f}/s; step={OVERLOAD_STEP_SECONDS}s"
        ),
        environment_definition=LOCK_ENV_DEFINITION,
        workload_id="WL-1",
        dimension_ids=("C",),
        duration_seconds=float(_CAPACITY_WINDOW_SECONDS + OVERLOAD_STEP_SECONDS),
        metrics=DistScaleXMetricsSnapshot(
            max_queue_depth=overload.max_queue_depth,
            error_rate=rate_from_counts(overload.submitted - observed["succeeded"], overload.submitted),
            extra={
                "saturated_capacity_per_sec": capacity["capacity_per_sec"],
                "target_offered_per_sec": overload.target_offered_per_sec,
                "actual_offered_per_sec": overload.actual_offered_per_sec,
                "offering_elapsed_seconds": overload.offering_elapsed_seconds,
                "max_tick_batch": float(overload.max_tick_batch),
                "submitted_overload": float(overload.submitted),
                "depth_when_offering_ended": float(overload.depth_samples[-1]),
                "depth_mean_first_sixth": first,
                "depth_mean_middle_sixth": middle,
                "depth_mean_last_sixth": last,
                "drain_seconds": drain_seconds,
                "succeeded": float(observed["succeeded"]),
                "depth_after_drain": float(overload.depth_after_drain),
            },
        ),
        fault_description="supplementary sustained overload",
        disposition=EvidenceDisposition.PASS,
    )
    path = write_p2_manifest(run_id=run_id, records=(record,), topology_description=record.topology_description)
    assert path.is_file()
