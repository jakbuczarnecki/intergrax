# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P31 point 8: set_decision takes the write lock before it reads."""

from __future__ import annotations

import sqlite3

import pytest
from intergrax.experiments.models import ExperimentDecision, RegisterExperimentRequest
from intergrax.experiments.store import SQLiteExperimentStore

pytestmark = [pytest.mark.unit]


def _traced(store: SQLiteExperimentStore, statements: list[str]) -> None:
    original = store._connection

    def _connection() -> sqlite3.Connection:
        conn = original()
        conn.set_trace_callback(statements.append)
        return conn

    store._connection = _connection  # type: ignore[method-assign]


def test_write_lock_is_taken_before_the_read(tmp_path) -> None:
    store = SQLiteExperimentStore(db_path=tmp_path / "experiments.db")
    record = store.register(RegisterExperimentRequest(hypothesis="h", capability="c"))
    statements: list[str] = []
    _traced(store, statements)

    store.set_decision(record.experiment_id, ExperimentDecision.KEEP, notes="n")

    begin = next(i for i, s in enumerate(statements) if s.startswith("BEGIN IMMEDIATE"))
    select = next(i for i, s in enumerate(statements) if "SELECT notes, tenant_id" in s)
    assert begin < select


def test_failed_decision_rolls_back_and_releases_the_write_lock(tmp_path) -> None:
    db = tmp_path / "experiments.db"
    store = SQLiteExperimentStore(db_path=db)
    with pytest.raises(ValueError, match="Experiment not found"):
        store.set_decision("missing", ExperimentDecision.KEEP)
    other = sqlite3.connect(db, timeout=0.1)
    try:
        other.execute("BEGIN IMMEDIATE")
        other.rollback()
    finally:
        other.close()
