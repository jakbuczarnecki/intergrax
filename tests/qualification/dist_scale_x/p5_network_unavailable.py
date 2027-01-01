# © Artur Czarnecki. All rights reserved.

"""P5 dimension I — connectivity / unavailable dependency (not consensus partition)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from tests.qualification.dist_scale_x._p4_support import (
    docker_pause_pg,
    docker_unpause_pg,
    prime_p4_qualification_stores,
    qual_pg_schema,
    resolve_pg_dsn,
)
from tests.qualification.dist_scale_x._p5_support import (
    P5_BROKER_OUTAGE_SECONDS,
    bounded_rabbit_outage,
    new_run_id,
    p5_record,
    require_p5_docker,
    require_p5_infra,
    write_p5_manifest,
)
from tests.qualification.dist_scale_x.evidence_schema import DistScaleXMetricsSnapshot
from tests.qualification.dist_scale_x.p4_persistence_op import execute_p4_persistence_op

pytestmark = [pytest.mark.qualification, pytest.mark.integration]


_OUTAGE_ATTEMPT_BOUND_SECONDS = 30.0
_BACKLOG_BEFORE_OUTAGE = 100
_PUBLISHED_AFTER_OUTAGE = 20
_HANDLING_SECONDS = 0.3
_DELIVERY_DEADLINE_SECONDS = 180.0


@dataclass(frozen=True, slots=True)
class PgPauseOutcome:
    attempted: int
    errors: int
    successes: int
    writer_finished: bool
    recovered: bool
    duration_seconds: float


def run_pg_pause_scenario(
    *,
    pause: Callable[[], None],
    unpause: Callable[[], None],
    execute: Callable[[int], object],
    writes: int = 30,
    interval_s: float = 0.1,
    pause_seconds: float = 60.0,
) -> PgPauseOutcome:
    """Writes against a paused store, then proves the writer ended and the store recovered."""
    errors: list[str] = []
    successes: list[int] = []

    def _writer() -> None:
        for index in range(writes):
            result = execute(index + 1)
            error = result.error  # type: ignore[attr-defined]
            if error:
                errors.append(error)
            else:
                successes.append(index)
            time.sleep(interval_s)

    started = time.perf_counter()
    thread = threading.Thread(target=_writer, daemon=True)
    pause()
    try:
        thread.start()
        thread.join(timeout=pause_seconds)
    finally:
        unpause()
    thread.join(timeout=120)
    finished = not thread.is_alive()
    post = execute(writes + 1)
    return PgPauseOutcome(
        attempted=len(errors) + len(successes),
        errors=len(errors),
        successes=len(successes),
        writer_finished=finished,
        recovered=not post.error,  # type: ignore[attr-defined]
        duration_seconds=time.perf_counter() - started,
    )


@dataclass(frozen=True, slots=True)
class OutageWorkloadOutcome:
    attempts: int
    errors: int
    max_attempt_seconds: float
    recovered: bool
    duration_seconds: float


def run_outage_workload(
    *,
    outage: Callable[[], None],
    publish: Callable[[], None],
    interval_s: float = 0.5,
) -> OutageWorkloadOutcome:
    """Publishes continuously while the outage runs, then once more to prove recovery."""
    stop = threading.Event()
    attempts: list[float] = []
    errors: list[str] = []

    def _load() -> None:
        while not stop.is_set():
            before = time.monotonic()
            try:
                publish()
            except Exception as exc:  # noqa: BLE001 - qualification surface
                errors.append(type(exc).__name__)
            attempts.append(time.monotonic() - before)
            stop.wait(interval_s)

    started = time.monotonic()
    thread = threading.Thread(target=_load, daemon=True)
    thread.start()
    try:
        outage()
    finally:
        stop.set()
        thread.join(timeout=60)
    duration = time.monotonic() - started
    if thread.is_alive():
        raise AssertionError("publisher did not return: errors are not bounded")
    try:
        publish()
        recovered = True
    except Exception:  # noqa: BLE001 - qualification surface
        recovered = False
    return OutageWorkloadOutcome(
        attempts=len(attempts),
        errors=len(errors),
        max_attempt_seconds=max(attempts, default=0.0),
        recovered=recovered,
        duration_seconds=duration,
    )


def test_p5_i_pg_pause_bounded_errors_recover() -> None:
    require_p5_infra()
    require_p5_docker()
    dsn = resolve_pg_dsn()
    schema = qual_pg_schema(new_run_id("i-pg"))
    prime_p4_qualification_stores(dsn, schema)

    def _execute(op_index: int) -> object:
        return execute_p4_persistence_op(
            dsn=dsn,
            schema=schema,
            tenant_id="tenant-a",
            op_index=op_index,
            payload_pad="i" * 512,
        )

    outcome = run_pg_pause_scenario(pause=docker_pause_pg, unpause=docker_unpause_pg, execute=_execute)
    assert outcome.writer_finished, "writes must end after unpause"
    assert outcome.attempted == 30
    assert outcome.errors, "expected errors during PG pause"
    assert outcome.recovered, "writes must recover after unpause"

    run_id = new_run_id("p5-i-pg")
    topo = "I-02 PG pause; fail-closed writes; recovery after unpause"
    write_p5_manifest(
        run_id=run_id,
        topology_description=topo,
        records=(
            p5_record(
                record_id=f"{run_id}-pg",
                workload_id="WL-5",
                dimension_ids=("I",),
                duration_seconds=outcome.duration_seconds,
                topology_description=topo,
                metrics=DistScaleXMetricsSnapshot(
                    extra={
                        "write_attempted": float(outcome.attempted),
                        "write_errors": float(outcome.errors),
                        "write_success": float(outcome.successes),
                    },
                ),
                fault_description="docker pause intergrax-postgresql",
            ),
        ),
    )


def test_p5_i_rabbit_outage_bounded_recovery(tmp_path: Path) -> None:
    require_p5_infra()
    require_p5_docker()
    from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
    from intergrax.integrations.providers.message_bus.rabbitmq.bundle import (
        create_rabbitmq_integration,
    )
    from intergrax.queueing.contracts.task_queue import TaskRequest
    from tests.qualification.dist_scale_x._p2_support import (
        P2_RABBIT_HOST,
        P2_RABBIT_PASS,
        P2_RABBIT_USER,
        rabbit_broker_ready,
    )

    assert rabbit_broker_ready()
    run_id = new_run_id("p5-i-rabbit")
    bundle = create_rabbitmq_integration(
        kv_store=SqliteDistributedKVStore(tmp_path / "broker_kv.db"),
        host=P2_RABBIT_HOST,
        username=P2_RABBIT_USER,
        password=P2_RABBIT_PASS,
        queue=f"dist-scale-x-p5-{run_id}",
    )

    def _publish() -> None:
        bundle.message_bus.enqueue(
            TaskRequest(
                tenant_id="tenant-a",
                run_id=f"r-{time.monotonic_ns()}",
                task_name="dist_scale_x.p5.outage",
                payload=b"x" * 512,
            ),
        )

    outcome = run_outage_workload(
        outage=lambda: bounded_rabbit_outage(P5_BROKER_OUTAGE_SECONDS),
        publish=_publish,
    )
    assert rabbit_broker_ready()
    assert outcome.errors, "expected publish errors during the outage"
    assert outcome.max_attempt_seconds < _OUTAGE_ATTEMPT_BOUND_SECONDS
    assert outcome.recovered, "publish must recover after the outage"
    topo = "I-01 Rabbit stop/start under publish load; bounded errors and recovery"
    write_p5_manifest(
        run_id=run_id,
        topology_description=topo,
        records=(
            p5_record(
                record_id=f"{run_id}-rb",
                workload_id="WL-6",
                dimension_ids=("I",),
                duration_seconds=outcome.duration_seconds,
                topology_description=topo,
                metrics=DistScaleXMetricsSnapshot(
                    extra={
                        "publish_attempts": float(outcome.attempts),
                        "publish_errors": float(outcome.errors),
                        "max_attempt_seconds": outcome.max_attempt_seconds,
                    },
                ),
                fault_description=f"docker stop intergrax-rabbitmq {P5_BROKER_OUTAGE_SECONDS}s",
            ),
        ),
    )


def test_p5_i_rabbit_outage_confirmed_messages_are_delivered(tmp_path: Path) -> None:
    """Every message the broker confirmed, before and after a restart, reaches a real consumer."""
    require_p5_infra()
    require_p5_docker()
    from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
    from intergrax.integrations.providers.message_bus.rabbitmq.bundle import (
        create_rabbitmq_integration,
    )
    from intergrax.queueing.contracts.task_queue import TaskRequest
    from tests.qualification.dist_scale_x._p2_support import (
        P2_RABBIT_HOST,
        P2_RABBIT_PASS,
        P2_RABBIT_USER,
        rabbit_broker_ready,
    )
    from tests.qualification.dist_scale_x.rabbit_delivery_accounting import (
        account_delivery,
        drain_deliveries,
    )

    assert rabbit_broker_ready()
    run_id = new_run_id("p5-i-delivery")
    bundle = create_rabbitmq_integration(
        kv_store=SqliteDistributedKVStore(tmp_path / "broker_kv.db"),
        host=P2_RABBIT_HOST,
        username=P2_RABBIT_USER,
        password=P2_RABBIT_PASS,
        queue=f"dist-scale-x-p5-{run_id}",
    )
    confirmed: list[str] = []
    delivered: list[str] = []
    publishing_done = threading.Event()

    def _publish() -> None:
        # enqueue returns only after the broker confirmed the publish
        handle = bundle.message_bus.enqueue(
            TaskRequest(
                tenant_id="tenant-a",
                run_id=f"r-{time.monotonic_ns()}",
                task_name="dist_scale_x.p5.delivery",
                payload=b"x" * 512,
            ),
        )
        confirmed.append(handle.task_id)

    for _ in range(_BACKLOG_BEFORE_OUTAGE):
        _publish()
    confirmed_before = len(confirmed)
    consumer_thread = threading.Thread(
        target=drain_deliveries,
        args=(bundle.consumer, delivered),
        kwargs={
            # slow enough that the backlog is still queued when the broker stops
            "handling_seconds": _HANDLING_SECONDS,
            "until": lambda: publishing_done.is_set() and set(confirmed) <= set(delivered),
            "deadline": time.monotonic() + _DELIVERY_DEADLINE_SECONDS,
        },
        daemon=True,
    )
    consumer_thread.start()
    outcome = run_outage_workload(
        outage=lambda: bounded_rabbit_outage(P5_BROKER_OUTAGE_SECONDS),
        publish=_publish,
    )
    assert rabbit_broker_ready()
    confirmed_through_outage = len(confirmed)
    for _ in range(_PUBLISHED_AFTER_OUTAGE):
        _publish()
    publishing_done.set()
    consumer_thread.join(timeout=_DELIVERY_DEADLINE_SECONDS)
    assert not consumer_thread.is_alive()

    accounting = account_delivery(confirmed, delivered)
    assert confirmed_before > 0 and len(confirmed) - confirmed_through_outage == _PUBLISHED_AFTER_OUTAGE
    assert outcome.errors, "expected publish errors during the outage"
    assert accounting.missing == (), f"confirmed and never delivered: {len(accounting.missing)}"

    topo = "I-01 Rabbit stop/start; product producer with confirms and consumer with ack after receipt"
    write_p5_manifest(
        run_id=run_id,
        topology_description=topo,
        records=(
            p5_record(
                record_id=f"{run_id}-dlv",
                workload_id="WL-6",
                dimension_ids=("I",),
                duration_seconds=outcome.duration_seconds,
                topology_description=topo,
                metrics=DistScaleXMetricsSnapshot(
                    extra={
                        "confirmed": float(accounting.confirmed),
                        "confirmed_before_outage": float(confirmed_before),
                        "delivered_confirmed": float(accounting.delivered_confirmed),
                        "duplicate_deliveries": float(accounting.duplicates),
                        "unconfirmed_delivered": float(accounting.unconfirmed_delivered),
                        "publish_errors": float(outcome.errors),
                    },
                ),
                fault_description=f"docker stop intergrax-rabbitmq {P5_BROKER_OUTAGE_SECONDS}s",
            ),
        ),
    )
