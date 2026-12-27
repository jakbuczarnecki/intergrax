"""AFS-W3-23-P13 defect 2: one unreadable paused checkpoint row must not hide the readable ones."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager

from intergrax.runtime.long_running.postgresql_task_checkpoint_store import PostgreSQLTaskCheckpointStore
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from tests.qualification.sched_01.test_sched_01_gates import _paused_checkpoint

_SECRET = "PAYLOAD-SECRET-DO-NOT-LOG"


def test_sqlite_list_paused_isolates_unreadable_row(tmp_path, caplog) -> None:
    db = tmp_path / "p13.db"
    store = SQLiteTaskCheckpointStore(db_path=db)
    good = _paused_checkpoint(tenant_id="tenant-good")
    bad = _paused_checkpoint(tenant_id="tenant-bad")
    store.save(good)
    store.save(bad)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE task_checkpoints SET task_snapshot_json = ? WHERE tenant_id = ?",
            (f'{{"broken": "{_SECRET}"', "tenant-bad"),
        )
    with caplog.at_level(logging.ERROR):
        paused = store.list_paused()
    assert [c.tenant_id for c in paused] == ["tenant-good"]
    text = caplog.text
    assert bad.checkpoint_id in text and bad.task_id in text
    assert "tenant-bad" not in text
    assert _SECRET not in text


def test_postgresql_list_paused_isolates_unreadable_row(caplog) -> None:
    cp = _paused_checkpoint(tenant_id="tenant-good")
    good = {
        "store_sequence": 1,
        "checkpoint_id": cp.checkpoint_id,
        "task_id": cp.task_id,
        "tenant_id": cp.tenant_id,
        "resume_token": cp.resume_token,
        "task_state": cp.task_state.value,
        "task_snapshot_json": json.dumps(cp.task_snapshot),
        "progress_message": cp.progress_message,
        "notify_channel": cp.notify_channel,
        "created_at_utc": cp.created_at_utc,
        "runtime_checkpoint_json": cp.runtime.model_dump_json() if cp.runtime else None,
        "checkpoint_revision": cp.revision,
    }
    bad = {
        **good,
        "store_sequence": 2,
        "checkpoint_id": "cp-bad",
        "tenant_id": "tenant-bad",
        "task_snapshot_json": f'{{"x": "{_SECRET}"',
    }

    class _Result:
        def fetchall(self):
            return [bad, good]

    class _Session:
        def execute(self, *_a, **_k):
            return _Result()

    class _Provider:
        @contextmanager
        def connection(self):
            yield _Session()

    store = object.__new__(PostgreSQLTaskCheckpointStore)
    store._provider = _Provider()
    with caplog.at_level(logging.ERROR):
        paused = store.list_paused()
    assert [c.checkpoint_id for c in paused] == [cp.checkpoint_id]
    assert "cp-bad" in caplog.text and cp.task_id in caplog.text
    assert "tenant-bad" not in caplog.text
    assert _SECRET not in caplog.text
