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


# --- ECS-S5-42-P33 V3-INFO-N2: the host passes its own checkpoint-store opener -----------------------------------


scheduled: list[tuple[object, object]] = []


def _patch_celery_wiring(monkeypatch: pytest.MonkeyPatch, *, create_app) -> None:
    from intergrax.queueing.providers.document_store import document_store_task_queue as dstq
    from intergrax.runtime.task import worker_bootstrap

    class _Celery:
        broker_url = "redis://x"
        backend_url = "redis://x"
        app_name = "app"

    monkeypatch.setattr(wiring, "_assert_durable_task_store", lambda _store: None)
    monkeypatch.setattr(wiring, "resolve_celery_queue_env_config", lambda **_k: _Celery())
    monkeypatch.setattr(wiring, "require_celery_broker_url_for_strict", lambda **_k: None)
    monkeypatch.setattr(wiring, "kv_store_survives_process_restart", lambda _kv: True)
    monkeypatch.setattr(dstq, "DocumentStoreTaskQueue", lambda *_a, **_k: object())
    monkeypatch.setattr(worker_bootstrap, "create_nexus_celery_worker_app", create_app)
    # The fake worker apps have no beat schedule; the republish scheduling has its own test below.
    scheduled.clear()
    monkeypatch.setattr(
        worker_bootstrap,
        "schedule_pending_wake_republish",
        lambda app, task_queue, **_k: scheduled.append((app, task_queue)),
    )


def _wire(**extra: object):
    return wiring.wire_optional_queue_execution(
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
        worker_idempotency_store_opener=lambda: _Closable(),  # type: ignore[arg-type,return-value]
        skill_pinning_store=object(),  # type: ignore[arg-type]
        **extra,  # type: ignore[arg-type]
    )


def test_host_checkpoint_store_opener_is_used_instead_of_the_default_and_closed_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intergrax.debug import store as debug_store

    host_ckpt = _Closable()
    boom = RuntimeError("worker creation failed")

    def _fail(**_kwargs: object) -> object:
        raise boom

    def _default_must_not_open() -> object:
        raise AssertionError("the default checkpoint store was opened although the host passed an opener")

    _patch_celery_wiring(monkeypatch, create_app=_fail)
    monkeypatch.setattr(debug_store, "open_default_task_checkpoint_persistence", _default_must_not_open)

    with pytest.raises(RuntimeError) as excinfo:
        _wire(worker_checkpoint_store_opener=lambda: host_ckpt)
    assert excinfo.value is boom
    assert host_ckpt.closed == 1


def test_host_checkpoint_store_is_handed_to_the_worker_and_closed_at_adapter_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intergrax.debug import store as debug_store

    host_ckpt = _Closable()
    seen: dict[str, object] = {}

    class _App(_Closable):
        def send_task(self, *_a: object, **_k: object) -> None:
            return None

    def _create(**kwargs: object) -> object:
        seen["checkpoint_store"] = kwargs["checkpoint_store"]
        return _App()

    _patch_celery_wiring(monkeypatch, create_app=_create)
    monkeypatch.setattr(debug_store, "open_default_task_checkpoint_persistence", lambda: _Closable())

    result = _wire(worker_checkpoint_store_opener=lambda: host_ckpt)

    assert seen["checkpoint_store"] is host_ckpt
    assert host_ckpt.closed == 0
    result.execution_adapter.shutdown()
    assert host_ckpt.closed == 1


def test_without_an_opener_the_default_checkpoint_store_is_still_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    from intergrax.debug import store as debug_store

    default_ckpt = _Closable()
    seen: dict[str, object] = {}

    class _App(_Closable):
        def send_task(self, *_a: object, **_k: object) -> None:
            return None

    def _create(**kwargs: object) -> object:
        seen["checkpoint_store"] = kwargs["checkpoint_store"]
        return _App()

    _patch_celery_wiring(monkeypatch, create_app=_create)
    monkeypatch.setattr(debug_store, "open_default_task_checkpoint_persistence", lambda: default_ckpt)

    _wire()

    assert seen["checkpoint_store"] is default_ckpt


def test_durable_celery_wiring_schedules_the_pending_wake_republish(monkeypatch: pytest.MonkeyPatch) -> None:
    from intergrax.queueing.providers.document_store.durable_wake_task_queue import DurableWakeTaskQueue

    class _App(_Closable):
        def send_task(self, *_a: object, **_k: object) -> None:
            return None

    app = _App()
    _patch_celery_wiring(monkeypatch, create_app=lambda **_k: app)

    _wire()

    assert len(scheduled) == 1
    assert scheduled[0][0] is app
    assert isinstance(scheduled[0][1], DurableWakeTaskQueue)
