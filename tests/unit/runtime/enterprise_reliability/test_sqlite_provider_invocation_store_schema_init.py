# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P26 F10: first-start schema creation is one atomic, re-checked transaction."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from intergrax.contracts.provider_invocation_store import ProviderInvocationPersistenceError
from intergrax.runtime.enterprise_reliability.sqlite_provider_invocation_store import (
    SQLiteProviderInvocationStore,
)

pytestmark = pytest.mark.unit


def _tables(db_path: Path) -> set[str]:
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    finally:
        conn.close()
    return {row[0] for row in rows}


def test_failure_midway_through_schema_creation_leaves_no_partial_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "crash.db"
    original = SQLiteProviderInvocationStore._create_schema_v1

    def _crash_after_first_table(conn: sqlite3.Connection) -> None:
        conn.execute("CREATE TABLE provider_invocation_store_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(SQLiteProviderInvocationStore, "_create_schema_v1", staticmethod(_crash_after_first_table))
    with pytest.raises(ProviderInvocationPersistenceError):
        SQLiteProviderInvocationStore(db_path)
    assert _tables(db_path) == set()

    monkeypatch.setattr(SQLiteProviderInvocationStore, "_create_schema_v1", staticmethod(original))
    store = SQLiteProviderInvocationStore(db_path)
    store.close()
    assert "provider_invocation_intents" in _tables(db_path)


def test_parallel_first_starts_all_succeed(tmp_path: Path) -> None:
    workers = 8
    for round_index in range(5):
        db_path = tmp_path / f"parallel-{round_index}.db"
        barrier = threading.Barrier(workers)

        def _start(
            _: int, db_path: Path = db_path, barrier: threading.Barrier = barrier
        ) -> SQLiteProviderInvocationStore:
            barrier.wait(10)
            return SQLiteProviderInvocationStore(db_path)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            stores = list(pool.map(_start, range(workers)))
        for store in stores:
            store.close()
        assert {
            "provider_invocation_store_meta",
            "provider_invocation_intents",
            "provider_invocation_outcomes",
        } <= _tables(db_path)


def test_partial_schema_from_an_older_crash_still_fails_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "partial.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE provider_invocation_store_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.commit()
    conn.close()
    with pytest.raises(ProviderInvocationPersistenceError, match="incomplete"):
        SQLiteProviderInvocationStore(db_path)
