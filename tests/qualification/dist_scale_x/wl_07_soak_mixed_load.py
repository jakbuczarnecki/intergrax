# © Artur Czarnecki. All rights reserved.

"""P6 WL-7 mixed soak (dimension M) — locked profile, see ``wl07_profile``."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.qualification.dist_scale_x._p2_support import pg_port_open, rabbit_broker_ready
from tests.qualification.dist_scale_x._p4_support import (
    prime_p4_qualification_stores,
    qual_pg_schema,
    resolve_pg_dsn,
)
from tests.qualification.dist_scale_x._p5_support import new_run_id
from tests.qualification.dist_scale_x._p6_support import (
    WL7_DURATION_SECONDS,
    WL7_LAT_SAMPLE_SECONDS,
    WL7_QUEUE_SAMPLE_SECONDS,
    WL7_RSS_SAMPLE_SECONDS,
    WL7_WORKERS,
    p6_record,
    write_p6_manifest,
)
from tests.qualification.dist_scale_x._worker_dsn import worker_env
from tests.qualification.dist_scale_x.evidence_schema import EvidenceDisposition
from tests.qualification.dist_scale_x.wl07_backends import (
    BrokerSlice,
    HttpSlice,
    PersistenceSlice,
    QueueSlices,
)
from tests.qualification.dist_scale_x.wl07_monitoring import (
    process_tree_rss_bytes,
    process_tree_thread_count,
)
from tests.qualification.dist_scale_x.wl07_profile import (
    DRIVERS,
    HOT_KEY_BURST,
    TENANTS,
    WL6_FAULT_PERCENT,
    blocked_reasons,
    disposition_for,
    fault_description_for,
    metrics_for,
    profile_violations,
    run_wl07_soak,
    select_envelope,
    write_monitoring_samples,
)

pytestmark = [pytest.mark.qualification, pytest.mark.integration, pytest.mark.slow]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_QUEUE_TASK = "dist_scale_x.p6.wl7"


def _spawn(args: list[str], env: dict[str, str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen([sys.executable, "-m", *args], cwd=_REPO_ROOT, env=env)


def worker_launch_specs(
    *,
    dsn: str,
    queue_schema: str,
    effect_db: Path,
    duration: float,
    env: dict[str, str],
) -> list[tuple[list[str], dict[str, str]]]:
    """Module arguments and child environment of every WL-7 worker; the DSN is only ever in an environment."""
    specs: list[tuple[list[str], dict[str, str]]] = []
    for index in range(WL7_WORKERS):
        specs.append(
            (
                [
                    "tests.qualification.dist_scale_x.p3_multiprocess_worker",
                    "--schema",
                    queue_schema,
                    "--task-name",
                    _QUEUE_TASK,
                    "--effect-db",
                    str(effect_db),
                    "--stop-idle-s",
                    str(duration + 300),
                ],
                worker_env(dsn, env),
            )
        )
        specs.append(
            (
                [
                    "celery",
                    "-A",
                    "testing_support.dist_scale_x_p3_wl6_celery_app",
                    "worker",
                    "-n",
                    f"dist-scale-x-wl7-{index}-{uuid.uuid4().hex[:6]}@%h",
                    "--pool=solo",
                    "-c",
                    "1",
                    "--loglevel=warning",
                ],
                env,
            )
        )
    return specs


def _stop(procs: list[subprocess.Popen[bytes]]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    for proc in procs:
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def require_wl07_backends() -> None:
    """The locked WL-7 needs every backend; without one the run is BLOCKED, not reduced."""
    import importlib.util

    missing = blocked_reasons(
        postgresql=pg_port_open(),
        rabbitmq=rabbit_broker_ready(),
        celery=importlib.util.find_spec("celery") is not None,
    )
    if missing:
        pytest.fail(f"QUALIFICATION BLOCKED: WL-7 requires {'; '.join(missing)}; no reduced workload is run")


def prepare_wl6_state(state_db: Path) -> None:
    """Fault injection on and the injected-fault counter present at 0 (a missing counter reads as not measured)."""
    from testing_support.dist_scale_x_wl6_state import INJECTED_FAULTS_METRIC, seed_metric, set_fault_injection

    set_fault_injection(state_db, True)
    seed_metric(state_db, INJECTED_FAULTS_METRIC)


def drive_wl07(
    *,
    executors: dict[str, Callable[..., Any]],
    negatives: dict[str, Callable[[], bool]],
    queue_depth: Callable[[], int | None],
    state_db: Path,
    duration: float,
    run: Callable[..., Any] = run_wl07_soak,
) -> Any:
    """The soak entry's wiring of the monitoring signals into the profile driver."""
    from testing_support.dist_scale_x_wl6_state import INJECTED_FAULTS_METRIC, read_metric

    return run(
        executors=executors,
        negatives=negatives,
        queue_depth=queue_depth,
        # Popen.pid can be a launcher on Windows: sum the whole process tree, not the spawned pids
        rss=process_tree_rss_bytes,
        rss_scope="harness process plus all descendants (launchers and workers), sum",
        wl6_faults=lambda: read_metric(state_db, INJECTED_FAULTS_METRIC),
        threads=process_tree_thread_count,
        duration_s=float(duration),
        workers=WL7_WORKERS,
        rss_every_s=float(WL7_RSS_SAMPLE_SECONDS),
        queue_every_s=float(WL7_QUEUE_SAMPLE_SECONDS),
        latency_window_s=float(WL7_LAT_SAMPLE_SECONDS),
    )


def test_p6_wl07_mixed_soak_stability(tmp_path: Path) -> None:
    require_wl07_backends()
    from intergrax.integrations.providers.document_store.postgresql.bundle import (
        create_postgresql_document_store,
    )
    from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
    from testing_support.dist_scale_x_p3_wl6_celery_app import build_wl6_celery_app

    duration = WL7_DURATION_SECONDS
    min_envelope = int(os.environ.get("DIST_SCALE_X_WL7_MIN_ENVELOPE_SECONDS", "14400"))
    envelope = select_envelope(duration, min_envelope)
    envelope_profile = envelope.profile
    envelope_complete = envelope.complete
    run_id = new_run_id("wl07-soak")
    dsn = resolve_pg_dsn()
    schema = qual_pg_schema(new_run_id("wl7"))
    queue_schema = f"dist_scale_x_p6_wl7q_{uuid.uuid4().hex}"
    prime_p4_qualification_stores(dsn, schema)
    queue = DocumentStoreTaskQueue(
        create_postgresql_document_store(tenant_schema=queue_schema, dsn=dsn),
    )
    session = _REPO_ROOT / ".tmp" / "session" / "dist-scale-x-p6-wl7" / run_id
    session.mkdir(parents=True, exist_ok=True)
    state_db = session / "wl6_state.db"
    kv_db = session / "wl6_kv.db"
    env = os.environ.copy()
    env["DIST_SCALE_X_P3_WL6_STATE_DB"] = str(state_db)
    env["DIST_SCALE_X_P3_WL6_KV_DB"] = str(kv_db)
    env["DIST_SCALE_X_P3_WL6_FAULT_PERCENT"] = str(WL6_FAULT_PERCENT)
    prepare_wl6_state(state_db)

    procs: list[subprocess.Popen[bytes]] = []
    try:
        for args, worker_environment in worker_launch_specs(
            dsn=dsn,
            queue_schema=queue_schema,
            effect_db=session / "effects.db",
            duration=duration,
            env=env,
        ):
            procs.append(_spawn(args, worker_environment))
        time.sleep(4.0)
        queue_slices = QueueSlices(queue, task_name=_QUEUE_TASK)
        persistence = PersistenceSlice(dsn=dsn, schema=schema)
        broker = BrokerSlice(build_wl6_celery_app(state_db=state_db, kv_db=kv_db), state_db)
        with HttpSlice(tmp_path) as http:
            result = drive_wl07(
                executors={
                    "WL-1": queue_slices.wl1,
                    "WL-3": queue_slices.wl3,
                    "WL-4": http.execute,
                    "WL-5": persistence.execute,
                    "WL-6": broker.execute,
                },
                negatives={
                    "mse_denial": http.mse_denial_holds,
                    "cross_tenant_queue_read": queue_slices.cross_tenant_read_denied,
                },
                queue_depth=lambda: queue_slices.queue_depth(TENANTS),
                state_db=state_db,
                duration=duration,
            )
        assert all(proc.poll() is None for proc in procs), "a WL-7 worker exited during the soak"
    finally:
        _stop(procs)

    topology = (
        f"WL-7 soak duration_s={duration}; workers={WL7_WORKERS} per queue backend; "
        f"tenants={len(TENANTS)}; driver_threads={DRIVERS}; hot_key_burst={HOT_KEY_BURST}; "
        "PG+DocumentStore queue+RabbitMQ+HTTP loopback; "
        f"queue_sample_s={WL7_QUEUE_SAMPLE_SECONDS}; rss_sample_s={WL7_RSS_SAMPLE_SECONDS}; "
        f"p95_window_s={WL7_LAT_SAMPLE_SECONDS}; min_envelope_s={min_envelope}; "
        f"{envelope.profile_text}"
    )
    disposition = disposition_for(result, envelope_complete=envelope_complete, envelope_profile=envelope_profile)
    manifest_path = write_p6_manifest(
        run_id=run_id,
        topology_description=topology,
        records=(
            p6_record(
                record_id=f"{run_id}-m",
                workload_id="WL-7",
                dimension_ids=("M",),
                duration_seconds=result.duration_seconds,
                topology_description=topology,
                metrics=metrics_for(
                    result,
                    envelope_complete=envelope_complete,
                    min_envelope_seconds=min_envelope,
                    envelope_profile=envelope_profile,
                ),
                fault_description=fault_description_for(result),
                disposition=disposition,
                correctness_violations=result.correctness_violations,
            ),
        ),
    )
    write_monitoring_samples(manifest_path, result)
    assert result.errors == 0, f"soak errors: {result.errors} {result.first_errors}"
    assert result.correctness_violations == ()
    assert profile_violations(result, envelope_complete=envelope_complete, envelope_profile=envelope_profile) == ()
    if disposition is not EvidenceDisposition.PASS:
        pytest.skip(
            envelope.skip_message,
        )
