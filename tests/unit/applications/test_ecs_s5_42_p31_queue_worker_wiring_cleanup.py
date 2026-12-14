# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P31 point 1: worker clients are closed when worker creation fails."""

from __future__ import annotations

import pytest
from intergrax.applications._shared import queue_worker_wiring as wiring
from intergrax.applications._shared.production_queue_resolver import ProductionQueueBackend

pytestmark = [pytest.mark.unit]


class _Closable:
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def test_stores_opened_for_worker_are_closed_when_worker_creation_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    from intergrax.debug import store as debug_store
    from intergrax.queueing.providers.document_store import document_store_task_queue as dstq
    from intergrax.runtime.task import worker_bootstrap

    worker_idem = _Closable()
    worker_ckpt = _Closable()
    boom = RuntimeError("worker creation failed")

    def _fail(**_kwargs: object) -> object:
        raise boom

    class _Celery:
        broker_url = "redis://x"
        backend_url = "redis://x"
        app_name = "app"

    monkeypatch.setattr(wiring, "_assert_durable_task_store", lambda _store: None)
    monkeypatch.setattr(wiring, "resolve_celery_queue_env_config", lambda **_k: _Celery())
    monkeypatch.setattr(wiring, "require_celery_broker_url_for_strict", lambda **_k: None)
    monkeypatch.setattr(wiring, "kv_store_survives_process_restart", lambda _kv: True)
    monkeypatch.setattr(debug_store, "open_default_task_checkpoint_persistence", lambda: worker_ckpt)
    monkeypatch.setattr(dstq, "DocumentStoreTaskQueue", lambda *_a, **_k: object())
    monkeypatch.setattr(worker_bootstrap, "create_nexus_celery_worker_app", _fail)

    with pytest.raises(RuntimeError) as excinfo:
        wiring.wire_optional_queue_execution(
            enabled=True,
            host_execution=object(),  # type: ignore[arg-type]
            registry=object(),  # type: ignore[arg-type]
            run_service=object(),  # type: ignore[arg-type]
            queue_backend=ProductionQueueBackend.CELERY,
            kv_store=object(),  # type: ignore[arg-type]
            causal_evidence_persistence=object(),  # type: ignore[arg-type]
            document_store=object(),  # type: ignore[arg-type]
            idempotency_store=_Closable(),  # type: ignore[arg-type]
            production_mode=True,
            worker_idempotency_store_opener=lambda: worker_idem,  # type: ignore[arg-type,return-value]
            skill_pinning_store=object(),  # type: ignore[arg-type]
        )
    assert excinfo.value is boom
    assert worker_idem.closed == 1
    assert worker_ckpt.closed == 1
