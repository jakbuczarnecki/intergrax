# © Artur Czarnecki. All rights reserved.

"""Celery dispatcher + RabbitMQ AMQP for DIST-SCALE-X P3 WL-6 (outside qual authority scan)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from celery import Celery
from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.queueing.worker_bootstrap import create_celery_worker_app
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel

from testing_support.dist_scale_x_wl6_state import (  # noqa: F401  (re-exported for the qualification tests)
    INJECTED_FAULTS_METRIC,
    bump_metric,
    inject_fault_if_selected,
    make_retry_hook,
    read_completed_logical_ids,
    read_metric,
    read_wl6_celery_metrics,
    record_attempt,
    record_effect,
    seed_metric,
    set_fault_injection,
)

P3_CELERY_TASK = "dist_scale_x.p3.wl6.celery"
_LOCK_TTL_SECONDS = 600
_RABBIT_HOST = "localhost"
_RABBIT_PORT = 5672
_RABBIT_USER = "intergrax"
_RABBIT_PASS = "intergrax"

WL6_RETRY_POLICY = RetryPolicy(
    max_retries=24,
    initial_backoff_seconds=0.15,
    backoff_multiplier=1.4,
    max_backoff_seconds=8.0,
    jitter=False,
    retry_on_lock_conflict=True,
    retry_on_handler_exception=True,
)


class _Out(BaseModel):
    logical_id: str
    ok: bool = True


def _broker_url() -> str:
    return f"amqp://{_RABBIT_USER}:{_RABBIT_PASS}@{_RABBIT_HOST}:{_RABBIT_PORT}//"


def build_wl6_celery_app(
    *,
    state_db: Path,
    kv_db: Path,
) -> Celery:
    registry = TaskExecutionRegistry()

    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key,
        execution_identity,
    ):
        _ = run_id, execution_identity
        bump_metric(state_db, "physical_attempts")
        body = json.loads(payload.decode("utf-8"))
        logical_id = str(body["logical_id"])
        if str(body.get("tenant_id")) != tenant_id:
            raise RuntimeError("tenant payload mismatch")
        inject_fault_if_selected(state_db, logical_id, record_attempt(state_db, logical_id))
        record_effect(state_db, logical_id)
        return ToolExecutionResult.ok(_Out(logical_id=logical_id))

    # the handler only writes the harness SQLite state; registration refuses an undeclared handler
    registry.register(P3_CELERY_TASK, mark_background_task_without_external_side_effects(handler))

    on_retry_scheduled = make_retry_hook(state_db)

    kv = SqliteDistributedKVStore(kv_db)

    return create_celery_worker_app(
        app_name="dist-scale-x-p3-wl6",
        broker_url=_broker_url(),
        backend_url="rpc://",
        registry=registry,
        idempotency_store=None,
        retry_policy=WL6_RETRY_POLICY,
        lock_ttl_seconds=_LOCK_TTL_SECONDS,
        completed_ttl_seconds=3600,
        on_retry_scheduled=on_retry_scheduled,
        kv_store=kv,
        causal_evidence_persistence=InMemoryCausalEvidencePersistence(),
    )


def _maybe_build_app() -> Celery:
    state = os.environ.get("DIST_SCALE_X_P3_WL6_STATE_DB")
    if not state:
        return Celery("dist-scale-x-p3-wl6-unconfigured")
    return build_wl6_celery_app(
        state_db=Path(state),
        kv_db=Path(os.environ["DIST_SCALE_X_P3_WL6_KV_DB"]),
    )


app = _maybe_build_app()
