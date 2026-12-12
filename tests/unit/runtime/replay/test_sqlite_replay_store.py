from __future__ import annotations

import sqlite3

import pytest
from intergrax.runtime.replay.contracts.artifact_dto import ArtifactDTO
from intergrax.runtime.replay.contracts.run_record_dto import RunRecordDTO
from intergrax.runtime.replay.sqlite_replay_store import (
    ReplayRunNotFoundError,
    ReplayStoreClosedError,
    ReplayStoreCorruptRecordError,
    ReplayStoreTenantMismatchError,
    SQLiteReplayArtifactStore,
    SQLiteRunRecordStore,
)

pytestmark = pytest.mark.unit


def _record(run_id: str = "run-1") -> RunRecordDTO:
    return RunRecordDTO(run_id=run_id, started_at=1.0, finished_at=2.0, status="completed", final_answer="a")


def test_reads_back_after_reopen(tmp_path) -> None:
    db = str(tmp_path / "replay.db")
    SQLiteRunRecordStore(db, tenant_id="t").save("t", _record())
    artifact = ArtifactDTO("a1", "n", "text", None, None)
    SQLiteReplayArtifactStore(db, tenant_id="t").save("t", "run-1", artifact)

    assert SQLiteRunRecordStore(db, tenant_id="t").get("t", "run-1") == _record()
    assert SQLiteReplayArtifactStore(db, tenant_id="t").list_for_run("t", "run-1") == [artifact]


@pytest.mark.parametrize("store_type", [SQLiteRunRecordStore, SQLiteReplayArtifactStore])
@pytest.mark.parametrize(("path", "tenant"), [("", "t"), (":memory:", "t"), ("file:x.db", "t"), ("x.db", "  ")])
def test_rejects_implicit_path_or_blank_tenant(store_type, path, tenant) -> None:
    with pytest.raises(ValueError):
        store_type(path, tenant_id=tenant)


def test_foreign_tenant_unknown_run_and_closed_store_raise(tmp_path) -> None:
    db = str(tmp_path / "replay.db")
    runs = SQLiteRunRecordStore(db, tenant_id="t")
    artifacts = SQLiteReplayArtifactStore(db, tenant_id="t")
    runs.save("t", _record())

    for call in (
        lambda: runs.get("other", "run-1"),
        lambda: runs.save("other", _record("run-2")),
        lambda: artifacts.list_for_run("other", "run-1"),
    ):
        with pytest.raises(ReplayStoreTenantMismatchError):
            call()
    with pytest.raises(ReplayRunNotFoundError):
        runs.get("t", "missing")
    with pytest.raises(ReplayRunNotFoundError):
        artifacts.list_for_run("t", "missing")
    with pytest.raises(ReplayRunNotFoundError):
        SQLiteRunRecordStore(db, tenant_id="other").get("other", "run-1")
    with pytest.raises(sqlite3.IntegrityError):
        runs.save("t", _record())

    runs.close()
    artifacts.close()
    with pytest.raises(ReplayStoreClosedError):
        runs.get("t", "run-1")
    with pytest.raises(ReplayStoreClosedError):
        artifacts.list_for_run("t", "run-1")


@pytest.mark.parametrize("payload", ["not json", "{}", "[1]"])
def test_unreadable_row_raises(tmp_path, payload) -> None:
    db = str(tmp_path / "replay.db")
    runs = SQLiteRunRecordStore(db, tenant_id="t")
    runs.save("t", _record())
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE replay_run_records SET record_json = ?", (payload,))
    with pytest.raises(ReplayStoreCorruptRecordError):
        runs.get("t", "run-1")
