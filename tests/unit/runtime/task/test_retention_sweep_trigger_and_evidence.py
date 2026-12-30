# © Artur Czarnecki. All rights reserved.

"""T-IGX-210-A: periodic retention sweep trigger and its audit evidence (T-IGX-051-B delta)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.artifact_ref import ArtifactRetentionClass
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
from intergrax.runtime.nexus.artifacts import retention
from intergrax.runtime.persistence.sqlite_opens import open_artifact_store_at
from intergrax.runtime.task.worker_bootstrap import (
    ARTIFACT_RETENTION_SWEEP_TRIGGER_NAME,
    schedule_artifact_retention_sweep,
)

pytestmark = [pytest.mark.unit]


class _BeatApp:
    """The two Celery app members the scheduler uses (celery is an optional dependency)."""

    def __init__(self) -> None:
        self.conf = SimpleNamespace(beat_schedule=None)
        self.tasks: dict = {}

    def task(self, *, name: str, shared: bool):
        return lambda fn: self.tasks.setdefault(name, fn)


def test_the_periodic_trigger_enqueues_one_sweep_per_tenant() -> None:
    app = _BeatApp()
    queue = MagicMock()

    schedule_artifact_retention_sweep(app, queue, tenant_ids=("t-a", "t-b"), interval_seconds=60.0)
    entry = app.conf.beat_schedule[ARTIFACT_RETENTION_SWEEP_TRIGGER_NAME]
    assert entry == {"task": ARTIFACT_RETENTION_SWEEP_TRIGGER_NAME, "schedule": 60.0}
    app.tasks[ARTIFACT_RETENTION_SWEEP_TRIGGER_NAME]()

    requests = [call.args[0] for call in queue.enqueue.call_args_list]
    assert [r.tenant_id for r in requests] == ["t-a", "t-b"]
    assert {r.task_name for r in requests} == {retention.ARTIFACT_RETENTION_SWEEP_TASK_NAME}
    assert len({r.idempotency_key for r in requests}) == 2


def test_a_padded_tenant_id_does_not_end_the_tick_for_the_tenants_after_it() -> None:
    app = _BeatApp()
    queue = DocumentStoreTaskQueue(InMemoryDocumentStore())

    schedule_artifact_retention_sweep(app, queue, tenant_ids=(" t-a ", "t-b"), interval_seconds=60.0)
    app.tasks[ARTIFACT_RETENTION_SWEEP_TRIGGER_NAME]()

    assert queue.claim_pending(tenant_id="t-a", limit=8)
    assert queue.claim_pending(tenant_id="t-b", limit=8)


@pytest.mark.parametrize(("tenants", "interval"), [((), 60.0), ((" ",), 60.0), (("t-a",), 0.0)])
def test_the_periodic_trigger_refuses_an_empty_schedule(tenants: tuple[str, ...], interval: float) -> None:
    with pytest.raises(ValueError):
        schedule_artifact_retention_sweep(_BeatApp(), MagicMock(), tenant_ids=tenants, interval_seconds=interval)


@pytest.mark.parametrize("deleted", [(), ("art-1",)])
def test_only_a_sweep_that_deletes_writes_audit_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deleted: tuple[str, ...]
) -> None:
    store = open_artifact_store_at(tmp_path / "a.db")
    sweeper = retention.ArtifactRetentionSweeper(store, allow_unaudited_deletion=True)
    monkeypatch.setattr(
        sweeper,
        "sweep",
        lambda tenant_id, **_: retention.RetentionSweepReport(
            tenant_id=tenant_id, examined=1, deleted_ids=deleted, protected_ids=()
        ),
    )
    monkeypatch.setattr(retention.ArtifactAccessContext, "for_background_execution", lambda **_: None)
    identity = MagicMock(tenant_id="t-a", run_id="run-1", attempt_id="att-1")
    produced: list = []
    original = store.put
    monkeypatch.setattr(store, "put", lambda artifact: produced.append(artifact) or original(artifact))

    result = retention.make_retention_sweep_handler(sweeper)(
        tenant_id="t-a", run_id="corr", payload=b"", idempotency_key=None, execution_identity=identity
    )

    assert result.success
    assert [a.retention_class for a in produced] == ([ArtifactRetentionClass.AUDIT_EVIDENCE] if deleted else [])
