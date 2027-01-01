# © Artur Czarnecki. All rights reserved.

"""P3 load on the product RabbitMQWorker: several OS processes, one killed while it holds a message."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest
from tests.qualification.dist_scale_x._p2_support import (
    P2_RABBIT_HOST,
    P2_RABBIT_PASS,
    P2_RABBIT_USER,
)
from tests.qualification.dist_scale_x._p3_support import (
    new_run_id,
    p3_record,
    require_p3_infra,
    write_p3_manifest,
)
from tests.qualification.dist_scale_x.evidence_schema import DistScaleXMetricsSnapshot
from tests.qualification.dist_scale_x.rabbit_load_worker import HANDLER_SECONDS, TASK_NAME, DeliveryLog
from tests.qualification.dist_scale_x.rabbit_worker_load_accounting import (
    account_worker_load,
    load_violations,
)

pytestmark = [pytest.mark.qualification, pytest.mark.integration]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TASKS = 400
_WORKERS = 3
_VICTIM = 0
_DEADLINE_SECONDS = 600.0
_TERMINAL = ("succeeded", "failed")


def test_p3_wl06_rabbitmq_worker_load_with_a_killed_process(tmp_path: Path) -> None:
    require_p3_infra()
    from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
    from intergrax.integrations.providers.message_bus.rabbitmq.bundle import (
        create_rabbitmq_integration,
    )
    from intergrax.queueing.contracts.task_queue import TaskRequest

    run_id = new_run_id("p3-wl06-rmq")
    queue_name = f"dist-scale-x-{run_id}"
    kv_db = tmp_path / "kv.db"
    delivery_db = tmp_path / "deliveries.db"
    log = DeliveryLog(delivery_db)
    bus = create_rabbitmq_integration(
        kv_store=SqliteDistributedKVStore(kv_db),
        host=P2_RABBIT_HOST,
        username=P2_RABBIT_USER,
        password=P2_RABBIT_PASS,
        queue=queue_name,
    ).message_bus
    handles = [
        bus.enqueue(
            TaskRequest(
                tenant_id=f"tenant-{index % 3}",
                run_id=f"{run_id}-{index}",
                task_name=TASK_NAME,
                payload=b"x" * 512,
            )
        )
        for index in range(_TASKS)
    ]

    def _statuses() -> dict[str, str | None]:
        found: dict[str, str | None] = {}
        for handle in handles:
            status = bus.get_status(handle)
            found[handle.task_id] = status.value if status.value in _TERMINAL else None
        return found

    def _command(worker_id: int) -> list[str]:
        return [
            sys.executable,
            "-m",
            "tests.qualification.dist_scale_x.rabbit_load_worker",
            "--queue",
            queue_name,
            "--kv-db",
            str(kv_db),
            "--delivery-db",
            str(delivery_db),
            "--worker-id",
            str(worker_id),
        ]

    started = time.monotonic()
    workers = [subprocess.Popen(_command(index), cwd=_REPO_ROOT) for index in range(_WORKERS)]
    try:
        victim = workers[_VICTIM]
        while time.monotonic() - started < _DEADLINE_SECONDS:
            # kill in the middle of the load, while the victim holds an unsettled message
            if len(log.deliveries()) >= _TASKS // 3 and log.unsettled(_VICTIM):
                victim.kill()
                victim.wait(timeout=30)
                break
            assert all(p.poll() is None for p in workers), "a worker process ended by itself"
            time.sleep(0.02)
        assert victim.poll() is not None, "the victim worker was never caught holding a message"
        time.sleep(HANDLER_SECONDS * 5)
        killed_holding = log.unsettled(_VICTIM)
        assert killed_holding, "the killed worker held no message: the kill did not interrupt a task"
        statuses = _statuses()
        while None in statuses.values() and time.monotonic() - started < _DEADLINE_SECONDS:
            assert all(p.poll() is None for p in workers[1:]), "a surviving worker process ended"
            time.sleep(1.0)
            statuses = _statuses()
    finally:
        for process in workers:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=30)

    duration = time.monotonic() - started
    accounting = account_worker_load(
        task_ids=[h.task_id for h in handles],
        statuses=statuses,
        deliveries=log.deliveries(),
    )
    assert load_violations(accounting, min_tasks=_TASKS, min_processes=_WORKERS) == ()

    topology = (
        f"P3 product RabbitMQWorker; {_WORKERS} OS processes; {_TASKS} tasks; one process killed while "
        "holding a message; SQLite KV shared; acknowledge after settlement (at least once)"
    )
    record = p3_record(
        run_id=run_id,
        suffix="wl06-rabbitmq-worker",
        workload_id="WL-6",
        dimension_ids=("C", "E"),
        duration_seconds=duration,
        topology_description=topology,
        fault_description="one RabbitMQWorker process killed mid-run",
        metrics=DistScaleXMetricsSnapshot(
            throughput_per_sec=accounting.submitted / duration,
            extra={
                "submitted": float(accounting.submitted),
                "succeeded": float(accounting.succeeded),
                "failed": float(accounting.failed),
                "redeliveries": float(accounting.redeliveries),
                "extra_deliveries": float(accounting.extra_deliveries),
                "held_by_killed_worker": float(len(killed_holding)),
            },
        ),
    )
    write_p3_manifest(run_id=run_id, records=(record,), topology_description=topology)
