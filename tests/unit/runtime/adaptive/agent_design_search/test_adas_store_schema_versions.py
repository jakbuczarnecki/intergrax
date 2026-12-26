# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P67: trial journal, aggregate accounting log and experience store version their payloads."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.memory.contracts.procedural_memory import (
    ProceduralMemoryScope,
    ProcedureMemoryViolation,
    ProcedureQuery,
    ProcedureRecord,
    ProcedureTypeRef,
    procedure_id_for_source_memory,
)
from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import AdasTrialObservation
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.resource_economics import AdasEconomicReport
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_store import (
    SCHEMA_ADAS_EXPERIENCE_PROCEDURE_V1,
    AdasExperienceSchemaError,
    SQLiteAdasExperienceStore,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_trial_journal import (
    SCHEMA_ADAS_TRIAL_JOURNAL_V1,
    AdasTrialJournalSchemaError,
    SQLiteAdasTrialJournal,
)
from intergrax.runtime.execution.budget.aggregate_accounting import (
    AccountingEvent,
    AccountingLimits,
    AccountingScope,
    ConsumptionKind,
    ExecutionAggregateAccounting,
    ModelPrice,
    ModelUsage,
    StaticPriceSource,
)
from intergrax.runtime.execution.budget.sqlite_accounting_store import (
    SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1,
    AccountingEventSchemaError,
    SqliteAccountingEventLog,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _lab_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ADAS SQLite store is LAB-only (AHS-W4-02); these tests exercise it in LAB."""
    monkeypatch.setenv("INTERGRAX_ENV", "dev")
    monkeypatch.setenv("INTERGRAX_ADAS_LAB", "1")


def _sql(db: Path, statement: str, *args: object) -> list[tuple[object, ...]]:
    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(statement, args).fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


def _strip_version(db: Path, table: str, column: str) -> None:
    for rowid, payload in _sql(db, f"SELECT rowid, {column} FROM {table}"):
        data = json.loads(str(payload))
        data.pop("schema_version")
        _sql(db, f"UPDATE {table} SET {column} = ? WHERE rowid = ?", json.dumps(data, sort_keys=True), rowid)


# ---- trial journal ----

_SCOPE = AdasExperimentScope("tenant-a", "ws-a", "scope")
_REPORT = AdasEconomicReport(2, 1, 10.0, None, 10.0, None, ("e1", "e2"))


def test_trial_journal_round_trip_carries_the_version(tmp_path: Path) -> None:
    db = tmp_path / "j.db"
    trial = AdasTrialObservation("c1", True, utility_delta=0.5)
    with SQLiteAdasTrialJournal(db) as journal:
        journal.record(_SCOPE, trial)
        journal.record_economics(_SCOPE, "run-1", _REPORT)
        assert journal.history(_SCOPE) == (trial,)
        assert journal.economics(_SCOPE) == (("run-1", _REPORT),)
    for table in ("adas_trials", "adas_economic_reports"):
        stored = json.loads(str(_sql(db, f"SELECT payload FROM {table}")[0][0]))
        assert stored["schema_version"] == SCHEMA_ADAS_TRIAL_JOURNAL_V1


def test_trial_journal_unknown_version_is_refused(tmp_path: Path) -> None:
    db = tmp_path / "j.db"
    with SQLiteAdasTrialJournal(db) as journal:
        journal.record(_SCOPE, AdasTrialObservation("c1", True))
        journal.record_economics(_SCOPE, "run-1", _REPORT)
    for table in ("adas_trials", "adas_economic_reports"):
        _sql(db, f"UPDATE {table} SET payload = replace(payload, ?, ?)", SCHEMA_ADAS_TRIAL_JOURNAL_V1, "other.v9")
    with SQLiteAdasTrialJournal(db) as journal:
        with pytest.raises(AdasTrialJournalSchemaError):
            journal.history(_SCOPE)
        with pytest.raises(AdasTrialJournalSchemaError):
            journal.economics(_SCOPE)
        with pytest.raises(AdasTrialJournalSchemaError):
            journal.record_economics(_SCOPE, "run-1", _REPORT)


def test_trial_journal_legacy_rows_are_read_unchanged_and_economics_stay_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "j.db"
    trial = AdasTrialObservation("c1", True, utility_delta=0.5)
    with SQLiteAdasTrialJournal(db) as journal:
        journal.record(_SCOPE, trial)
        journal.record_economics(_SCOPE, "run-1", _REPORT)
    _strip_version(db, "adas_trials", "payload")
    _strip_version(db, "adas_economic_reports", "payload")
    before = _sql(db, "SELECT payload FROM adas_trials UNION ALL SELECT payload FROM adas_economic_reports")
    with SQLiteAdasTrialJournal(db) as journal:
        assert journal.history(_SCOPE) == (trial,)
        assert journal.economics(_SCOPE) == (("run-1", _REPORT),)
        journal.record_economics(_SCOPE, "run-1", _REPORT)
        other = AdasEconomicReport(2, 2, 10.0, None, 5.0, None, ("e1", "e2"))
        with pytest.raises(ValueError, match="different economic report"):
            journal.record_economics(_SCOPE, "run-1", other)
    after = _sql(db, "SELECT payload FROM adas_trials UNION ALL SELECT payload FROM adas_economic_reports")
    assert after == before


# ---- accounting log ----

_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_PRICES = StaticPriceSource({"m-aux": ModelPrice("p1", 0.5, 1.0)})
_ACC_SCOPE = AccountingScope("t", "w", "s")


def test_accounting_event_is_versioned_in_the_row_not_in_the_payload(tmp_path: Path) -> None:
    db = tmp_path / "a.db"
    log = SqliteAccountingEventLog(db)
    event = AccountingEvent(_ACC_SCOPE, "k", "key-1", {"a": 1})
    log.append(event)
    stored = json.loads(str(_sql(db, "SELECT payload FROM aggregate_accounting_events")[0][0]))
    assert stored["schema_version"] == SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1
    assert log.load() == (event,)
    assert "schema_version" not in log.load()[0].payload
    log.close()


def test_accounting_payload_with_the_reserved_key_is_refused_not_overwritten(tmp_path: Path) -> None:
    log = SqliteAccountingEventLog(tmp_path / "a.db")
    with pytest.raises(AccountingEventSchemaError):
        log.append(AccountingEvent(_ACC_SCOPE, "k", "key-1", {"schema_version": "mine"}))
    assert log.load() == ()
    log.close()


def test_accounting_unknown_version_is_refused_on_load(tmp_path: Path) -> None:
    db = tmp_path / "a.db"
    log = SqliteAccountingEventLog(db)
    log.append(AccountingEvent(_ACC_SCOPE, "k", "key-1", {"a": 1}))
    log.close()
    conn = sqlite3.connect(db)
    conn.execute("DROP TRIGGER aggregate_accounting_events_no_update")
    conn.execute("UPDATE aggregate_accounting_events SET payload = replace(payload, ?, ?)", ("v1", "v9"))
    conn.commit()
    conn.close()
    with pytest.raises(AccountingEventSchemaError, match="unsupported accounting event schema version"):
        SqliteAccountingEventLog(db).load()


def test_accounting_restart_replay_over_legacy_and_new_rows(tmp_path: Path) -> None:
    first_db = tmp_path / "a.db"
    first = ExecutionAggregateAccounting(_PRICES, store=SqliteAccountingEventLog(first_db))
    first.open_scope(_ACC_SCOPE, AccountingLimits(5, 1000.0, 10.0, _NOW + timedelta(hours=1)))
    first.record_model_call(
        _ACC_SCOPE, "c1", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("m-aux", 1, 1),), wall_seconds=None
    )
    first._store.close()  # type: ignore[attr-defined]
    expected = ExecutionAggregateAccounting(_PRICES, store=SqliteAccountingEventLog(first_db)).records(_ACC_SCOPE)

    # The first event becomes a legacy row (no version key); the later ones stay versioned.
    mixed_db = tmp_path / "mixed.db"
    log = SqliteAccountingEventLog(mixed_db)
    log.load()  # creates the table
    log.close()
    src = sqlite3.connect(first_db)
    rows = src.execute(
        "SELECT tenant_id, workspace_id, scope_ref, kind, event_key, payload "
        "FROM aggregate_accounting_events ORDER BY seq"
    ).fetchall()
    src.close()
    assert len(rows) >= 2
    dst = sqlite3.connect(mixed_db)
    for index, row in enumerate(rows):
        payload = row[5]
        if index == 0:
            data = json.loads(payload)
            data.pop("schema_version")
            payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
        dst.execute(
            "INSERT INTO aggregate_accounting_events (tenant_id, workspace_id, scope_ref, kind, event_key, payload)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (*row[:5], payload),
        )
    dst.commit()
    dst.close()
    before = _sql(mixed_db, "SELECT payload FROM aggregate_accounting_events ORDER BY seq")
    replayed = ExecutionAggregateAccounting(_PRICES, store=SqliteAccountingEventLog(mixed_db))
    assert replayed.records(_ACC_SCOPE) == expected
    replayed._store.close()  # type: ignore[attr-defined]
    assert _sql(mixed_db, "SELECT payload FROM aggregate_accounting_events ORDER BY seq") == before


# ---- experience store ----

_PSCOPE = ProceduralMemoryScope(tenant_id="tenant-a", user_id="user-a", workspace_id="ws-a")


def _record(source: str = "mem-1") -> ProcedureRecord:
    return ProcedureRecord(
        procedure_id=procedure_id_for_source_memory(_PSCOPE, source),
        procedure_type=ProcedureTypeRef("adas_harness_experience"),
        title="t",
        source_memory_id=source,
        source_memory_revision=1,
        created_at="2026-01-01T00:00:00+00:00",
    )


def test_experience_round_trip_carries_the_version(tmp_path: Path) -> None:
    db = tmp_path / "e.db"
    with SQLiteAdasExperienceStore(db) as store:
        record = store.upsert_procedure(_PSCOPE, _record())
        assert store.get_procedure(_PSCOPE, record.procedure_id) == record
    stored = json.loads(str(_sql(db, "SELECT payload_json FROM adas_experience_procedures")[0][0]))
    assert stored["schema_version"] == SCHEMA_ADAS_EXPERIENCE_PROCEDURE_V1


def test_experience_unknown_version_is_refused(tmp_path: Path) -> None:
    db = tmp_path / "e.db"
    with SQLiteAdasExperienceStore(db) as store:
        record = store.upsert_procedure(_PSCOPE, _record())
    _sql(
        db,
        "UPDATE adas_experience_procedures SET payload_json = replace(payload_json, ?, ?)",
        "procedure.v1",
        "procedure.v9",
    )
    with SQLiteAdasExperienceStore(db) as store:
        with pytest.raises(AdasExperienceSchemaError, match="unsupported procedure schema version"):
            store.get_procedure(_PSCOPE, record.procedure_id)
        with pytest.raises(ProcedureMemoryViolation):
            store.query_procedure_candidates(_PSCOPE, ProcedureQuery())


def test_experience_legacy_row_is_read_unchanged(tmp_path: Path) -> None:
    db = tmp_path / "e.db"
    with SQLiteAdasExperienceStore(db) as store:
        record = store.upsert_procedure(_PSCOPE, _record())
    _strip_version(db, "adas_experience_procedures", "payload_json")
    before = _sql(db, "SELECT payload_json FROM adas_experience_procedures")
    with SQLiteAdasExperienceStore(db) as store:
        assert store.get_procedure(_PSCOPE, record.procedure_id) == record
        assert len(store.query_procedure_candidates(_PSCOPE, ProcedureQuery())) == 1
    assert _sql(db, "SELECT payload_json FROM adas_experience_procedures") == before
