# © Artur Czarnecki. All rights reserved.

"""ECS-S1-08 proof: durable tenant-bound run record and replay stores (existing owner mechanism)."""

from __future__ import annotations

import inspect
import sqlite3

import pytest
from intergrax.runtime.replay import sqlite_replay_store as module
from intergrax.runtime.replay.contracts.artifact_dto import ArtifactDTO
from intergrax.runtime.replay.contracts.artifact_store import ReplayArtifactStore
from intergrax.runtime.replay.contracts.run_record_dto import RunRecordDTO
from intergrax.runtime.replay.contracts.run_record_store import RunRecordStore
from intergrax.runtime.replay.sqlite_replay_store import (
    ReplayRunNotFoundError,
    ReplayStoreClosedError,
    ReplayStoreCorruptRecordError,
    ReplayStoreTenantMismatchError,
    SQLiteReplayArtifactStore,
    SQLiteRunRecordStore,
)
from tests.qualification.state_x._state_x_explicit_mechanism_classifications import (
    EXPLICIT_MECHANISM_CLASSIFICATIONS,
)

pytestmark = [pytest.mark.qualification]

_STORES = [SQLiteRunRecordStore, SQLiteReplayArtifactStore]


def _record(run_id: str = "run-1") -> RunRecordDTO:
    return RunRecordDTO(run_id=run_id, started_at=1.0, finished_at=2.0, status="completed", final_answer="a")


def test_stores_implement_the_existing_contracts() -> None:
    assert issubclass(SQLiteReplayArtifactStore, ReplayArtifactStore)
    for name in ("get",):
        assert callable(getattr(SQLiteRunRecordStore, name))
    assert RunRecordStore.__name__ == "RunRecordStore"


@pytest.mark.parametrize("store_type", _STORES)
def test_no_default_path_or_tenant(store_type) -> None:
    params = inspect.signature(store_type.__init__).parameters
    assert params["db_path"].default is inspect.Parameter.empty
    assert params["tenant_id"].default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        store_type()  # type: ignore[call-arg]


@pytest.mark.parametrize("store_type", _STORES)
@pytest.mark.parametrize("path", ["", "   ", ":memory:", "file:x.db?mode=memory"])
def test_missing_or_in_memory_path_fails_at_construction(store_type, path) -> None:
    with pytest.raises(ValueError):
        store_type(path, tenant_id="t")


@pytest.mark.parametrize("store_type", _STORES)
@pytest.mark.parametrize("tenant", ["", "   "])
def test_empty_tenant_fails_at_construction(store_type, tenant, tmp_path) -> None:
    with pytest.raises(ValueError):
        store_type(str(tmp_path / "r.db"), tenant_id=tenant)
    assert not (tmp_path / "r.db").exists()


def test_reopen_round_trip(tmp_path) -> None:
    db = str(tmp_path / "r.db")
    artifact = ArtifactDTO("a1", "n", "text", None, None)
    runs = SQLiteRunRecordStore(db, tenant_id="t")
    runs.save("t", _record())
    arts = SQLiteReplayArtifactStore(db, tenant_id="t")
    arts.save("t", "run-1", artifact)
    runs.close()
    arts.close()
    assert SQLiteRunRecordStore(db, tenant_id="t").get("t", "run-1") == _record()
    assert SQLiteReplayArtifactStore(db, tenant_id="t").list_for_run("t", "run-1") == [artifact]


def test_typed_negatives(tmp_path) -> None:
    db = str(tmp_path / "r.db")
    runs = SQLiteRunRecordStore(db, tenant_id="t")
    arts = SQLiteReplayArtifactStore(db, tenant_id="t")
    runs.save("t", _record())
    with pytest.raises(ReplayStoreTenantMismatchError):
        runs.get("other", "run-1")
    with pytest.raises(ReplayStoreTenantMismatchError):
        arts.list_for_run("other", "run-1")
    with pytest.raises(ReplayRunNotFoundError):
        runs.get("t", "unknown")
    with pytest.raises(ReplayRunNotFoundError):
        arts.list_for_run("t", "unknown")
    with pytest.raises(ReplayRunNotFoundError):
        SQLiteRunRecordStore(db, tenant_id="other").get("other", "run-1")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE replay_run_records SET record_json = 'garbage'")
    with pytest.raises(ReplayStoreCorruptRecordError):
        runs.get("t", "run-1")
    runs.close()
    arts.close()
    with pytest.raises(ReplayStoreClosedError):
        runs.get("t", "run-1")
    with pytest.raises(ReplayStoreClosedError):
        arts.list_for_run("t", "run-1")


def test_module_has_no_in_memory_or_default_store_factory() -> None:
    source = inspect.getsource(module)
    assert "InMemory" not in source
    assert "import sqlite3" in source


def test_durable_module_is_classified_in_state_x() -> None:
    entry = EXPLICIT_MECHANISM_CLASSIFICATIONS["path:intergrax/runtime/replay/sqlite_replay_store.py"]
    assert entry.classification == "outside_state_x"
    assert entry.corruption_behavior == "fail closed on unreadable rows"
    assert entry.canonical_truth is False
