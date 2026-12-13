"""Concurrent open of one SQLite database must not fail in the schema migration (AFS-W2-08-P27).

Every scenario forces the interleaving that broke the CI shard deterministically: while the
main thread (opener A) is about to run ``ALTER TABLE ... ADD COLUMN <column>``, a second opener
B on the same database file is started and A waits until B has either read the table columns
(unserialized migration) or is queued on the write lock (serialized migration). A then runs its
ALTER. An unserialized migration lets B see the column missing as well, so one ALTER fails with
``duplicate column name``. No sleeps decide the order; the only timeout is a hang guard.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from intergrax.agents.persistence.checkpoint_store import SQLiteAgentCheckpointStore
from intergrax.agents.persistence.compensation_queue_store import SQLiteCompensationQueueStore
from intergrax.experiments.store import SQLiteExperimentStore
from intergrax.runtime.context_lifecycle.sqlite_repository import SQLiteOptimizationArtifactRepository
from intergrax.runtime.execution.decision_finalization_conformance import (
    conformance_artifact_payload_codec_registry,
)
from intergrax.runtime.execution.sqlite_decision_checkpoint_persistence import (
    SQLiteDecisionCheckpointPersistence,
)
from intergrax.runtime.human.store import SQLiteHumanDecisionStore
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.task_memory.stores.sqlite_task_memory_store import SQLiteTaskMemoryStore
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.utils.sqlite_schema_migration import locked_schema_migration

_HANG_GUARD_SECONDS = 60.0
_REAL_CONNECT = sqlite3.connect


@dataclass(frozen=True)
class _Case:
    name: str
    factory: Callable[[Path], Any]
    table: str
    column: str
    fresh: bool


_CASES = (
    _Case(
        "long_running_fresh",
        lambda p: SQLiteTaskCheckpointStore(db_path=p),
        "task_checkpoints",
        "runtime_checkpoint_json",
        True,
    ),
    _Case(
        "long_running_legacy_resumes",
        lambda p: SQLiteTaskCheckpointStore(db_path=p),
        "scheduled_resumes",
        "started_count",
        False,
    ),
    _Case(
        "idempotency_fresh",
        lambda p: SQLiteIdempotencyStore(str(p)),
        "idempotency_ledger",
        "external_effect_may_have_started",
        True,
    ),
    _Case(
        "agent_checkpoint_legacy", lambda p: SQLiteAgentCheckpointStore(p), "agent_run_checkpoints", "revision", False
    ),
    _Case("compensation_queue_legacy", lambda p: SQLiteCompensationQueueStore(p), "compensation_jobs", "fence", False),
    _Case("experiments_legacy", lambda p: SQLiteExperimentStore(db_path=p), "experiments", "tenant_id", False),
    _Case(
        "human_decisions_legacy",
        lambda p: SQLiteHumanDecisionStore(db_path=p),
        "human_decisions",
        "approver_json",
        False,
    ),
    _Case("task_memory_legacy", lambda p: SQLiteTaskMemoryStore(db_path=p), "task_memory", "schema_version", False),
    _Case(
        "decision_checkpoint_legacy",
        lambda p: SQLiteDecisionCheckpointPersistence(
            db_path=p,
            payload_codecs=conformance_artifact_payload_codec_registry(),
        ),
        "decision_checkpoints",
        "snapshot_revision",
        False,
    ),
    _Case(
        "context_lifecycle_legacy",
        lambda p: SQLiteOptimizationArtifactRepository(str(p)),
        "optimization_artifacts",
        "ownership_kind",
        False,
    ),
)


class _Scenario:
    def __init__(self, *, table: str, column: str, main_thread: threading.Thread) -> None:
        self.main_thread = main_thread
        self.alter_marker = f"add column {column}"
        self.check_marker = f"pragma table_info({table})"
        self.second_opener_progressed = threading.Event()
        self.second_opener: threading.Thread | None = None
        self.second_error: BaseException | None = None
        self.start_second_opener: Callable[[], None] = lambda: None
        self._fired = False

    def observe(self, sql: str) -> None:
        text = re.sub(r"\s+", " ", sql).strip().lower()
        if threading.current_thread() is self.main_thread:
            if not self._fired and text.startswith("alter table") and self.alter_marker in text:
                self._fired = True
                self.start_second_opener()
                assert self.second_opener_progressed.wait(_HANG_GUARD_SECONDS)
        elif text.startswith("begin") or self.check_marker in text:
            self.second_opener_progressed.set()


def _tracing_connect(scenario: _Scenario) -> Callable[..., sqlite3.Connection]:
    class _Tracing(sqlite3.Connection):
        def execute(self, sql: str, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
            scenario.observe(sql)
            return super().execute(sql, *args, **kwargs)

        def executescript(self, sql_script: str) -> sqlite3.Cursor:
            scenario.observe(sql_script)
            return super().executescript(sql_script)

    def connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _Tracing)
        return _REAL_CONNECT(*args, **kwargs)

    return connect


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c.name)
def test_second_opener_between_check_and_alter_does_not_fail(
    case: _Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "shared.db"
    if not case.fresh:
        case.factory(db_path)
        raw = _REAL_CONNECT(db_path)
        try:
            raw.execute(f"ALTER TABLE {case.table} DROP COLUMN {case.column}")
            raw.commit()
        finally:
            raw.close()

    scenario = _Scenario(
        table=case.table,
        column=case.column,
        main_thread=threading.current_thread(),
    )

    def run_second_opener() -> None:
        try:
            case.factory(db_path)
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
            scenario.second_error = exc
            scenario.second_opener_progressed.set()

    def start_second_opener() -> None:
        scenario.second_opener = threading.Thread(target=run_second_opener, daemon=True)
        scenario.second_opener.start()

    scenario.start_second_opener = start_second_opener
    monkeypatch.setattr(sqlite3, "connect", _tracing_connect(scenario))

    case.factory(db_path)

    assert scenario.second_opener is not None, "the first opener never reached its ALTER"
    scenario.second_opener.join(_HANG_GUARD_SECONDS)
    assert not scenario.second_opener.is_alive()
    assert scenario.second_error is None

    monkeypatch.undo()
    check = _REAL_CONNECT(db_path)
    try:
        columns = {row[1] for row in check.execute(f"PRAGMA table_info({case.table})")}
    finally:
        check.close()
    assert case.column in columns


def test_locked_schema_migration_commits_and_holds_the_write_lock(tmp_path: Path) -> None:
    db_path = tmp_path / "lock.db"
    first = _REAL_CONNECT(db_path, timeout=0)
    second = _REAL_CONNECT(db_path, timeout=0)
    try:
        with locked_schema_migration(first):
            first.execute("CREATE TABLE t (a INTEGER)")
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                second.execute("BEGIN IMMEDIATE")
        assert not first.in_transaction
        second.execute("BEGIN IMMEDIATE")
        second.rollback()
        assert first.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 0
    finally:
        first.close()
        second.close()


def test_locked_schema_migration_rolls_back_on_error(tmp_path: Path) -> None:
    db_path = tmp_path / "rollback.db"
    conn = _REAL_CONNECT(db_path)
    try:
        with pytest.raises(RuntimeError, match="boom"):
            with locked_schema_migration(conn):
                conn.execute("CREATE TABLE t (a INTEGER)")
                raise RuntimeError("boom")
        assert not conn.in_transaction
        assert conn.execute("SELECT name FROM sqlite_master WHERE name = 't'").fetchone() is None
    finally:
        conn.close()
