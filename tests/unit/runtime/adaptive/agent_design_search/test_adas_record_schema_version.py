# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P64: the selection report store and the W2 store write and check a payload schema version."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchiveError
from intergrax.runtime.adaptive.agent_design_search.contracts import SearchSelectionOutcome
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    SCHEMA_SELECTION_REPORT_V1,
    InMemorySelectionReportStore,
    SelectionReport,
    SelectionReportSchemaError,
    SQLiteSelectionReportStore,
)
from intergrax.runtime.adaptive.agent_design_search.w2_store import (
    SCHEMA_ADAS_W2_RECORD_V1,
    InMemoryW2Store,
    SQLiteW2Store,
    W2RecordSchemaError,
    W2ResourceAccounting,
    W2SearchResult,
)

from .test_ahs_w3_04_selection_robustness import TENANT, _report

pytestmark = pytest.mark.unit


def _sql(db: Path, statement: str, *args: object) -> list[tuple[object, ...]]:
    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(statement, args).fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


def _legacy_report_row(db: Path) -> None:
    payload = json.loads(_sql(db, "SELECT payload FROM adas_selection_reports")[0][0])
    payload.pop("schema_version")
    _sql(db, "UPDATE adas_selection_reports SET payload = ?", json.dumps(payload, sort_keys=True))


@pytest.fixture(params=["memory", "sqlite"])
def report_store(request: pytest.FixtureRequest, tmp_path: Path):
    return (
        InMemorySelectionReportStore() if request.param == "memory" else SQLiteSelectionReportStore(tmp_path / "r.db")
    )


def test_new_report_carries_the_version(tmp_path: Path) -> None:
    _, report = _report()
    db = tmp_path / "r.db"
    SQLiteSelectionReportStore(db).put(report)
    stored = json.loads(_sql(db, "SELECT payload FROM adas_selection_reports")[0][0])
    assert stored["schema_version"] == SCHEMA_SELECTION_REPORT_V1
    assert SQLiteSelectionReportStore(db).get(TENANT, "ws-a", "run-1") == report


def test_unknown_report_version_is_refused_on_read_and_put(tmp_path: Path) -> None:
    _, report = _report()
    db = tmp_path / "r.db"
    store = SQLiteSelectionReportStore(db)
    store.put(report)
    _sql(
        db,
        "UPDATE adas_selection_reports SET payload = replace(payload, ?, ?)",
        SCHEMA_SELECTION_REPORT_V1,
        "adas_selection_report.v9",
    )
    with pytest.raises(SelectionReportSchemaError, match="unsupported selection report schema version"):
        store.get(TENANT, "ws-a", "run-1")
    with pytest.raises(SelectionReportSchemaError):
        store.put(report)


def test_in_memory_refuses_unknown_version() -> None:
    _, report = _report()
    store = InMemorySelectionReportStore()
    store.put(report)
    key = (TENANT, "ws-a", "run-1")
    store._reports[key] = store._reports[key].replace(SCHEMA_SELECTION_REPORT_V1, "other")
    with pytest.raises(SelectionReportSchemaError):
        store.get(*key)


def test_legacy_report_row_is_read_unchanged_and_reput_is_idempotent(tmp_path: Path) -> None:
    _, report = _report()
    db = tmp_path / "r.db"
    store = SQLiteSelectionReportStore(db)
    store.put(report)
    _legacy_report_row(db)
    before = _sql(db, "SELECT payload FROM adas_selection_reports")
    assert store.get(TENANT, "ws-a", "run-1") == report
    store.put(report)
    with pytest.raises(ValueError, match="different selection report"):
        store.put(report.model_copy(update={"decision_reason": "x"}))
    assert _sql(db, "SELECT payload FROM adas_selection_reports") == before  # never rewritten


def test_tampered_legacy_and_versioned_report_rows_are_refused(tmp_path: Path) -> None:
    _, report = _report()
    for legacy in (False, True):
        db = tmp_path / f"r{legacy}.db"
        store = SQLiteSelectionReportStore(db)
        store.put(report)
        if legacy:
            _legacy_report_row(db)
        _sql(
            db,
            "UPDATE adas_selection_reports SET payload = replace(payload, ?, ?)",
            '"decision_reason": "candidate_improves_on_baseline"',
            '"decision_reason": "tampered"',
        )
        with pytest.raises(ValueError, match="does not match its digest"):
            store.get(TENANT, "ws-a", "run-1")


def test_report_store_conflicting_put_is_refused(report_store) -> None:
    _, report = _report()
    report_store.put(report)
    report_store.put(report)
    with pytest.raises(ValueError, match="different selection report"):
        report_store.put(report.model_copy(update={"decision_reason": "x"}))
    assert isinstance(report_store.get(TENANT, "ws-a", "run-1"), SelectionReport)


# ---- W2 store ----


def _result(**overrides: object) -> W2SearchResult:
    fields: dict[str, object] = {
        "search_run_id": "run-1",
        "objective_id": "obj",
        "tenant_id": "t1",
        "workspace_id": "w1",
        "status": "completed",
        "selection_outcome": SearchSelectionOutcome.RETAIN_BASELINE,
        "stop_reason": "done",
        "resource_accounting": W2ResourceAccounting(
            tokens_consumed=1.0, monetary_consumed=None, root_executions_consumed=2
        ),
    }
    fields.update(overrides)
    return W2SearchResult(**fields)


def _w2_legacy(db: Path) -> None:
    payload = json.loads(_sql(db, "SELECT payload FROM adas_w2_records")[0][0])
    payload.pop("schema_version")
    _sql(db, "UPDATE adas_w2_records SET payload = ?", json.dumps(payload))


def test_w2_record_carries_the_version_and_round_trips(tmp_path: Path) -> None:
    db = tmp_path / "w2.db"
    store = SQLiteW2Store(db)
    store.append_search_result(_result())
    assert (
        json.loads(_sql(db, "SELECT payload FROM adas_w2_records")[0][0])["schema_version"] == SCHEMA_ADAS_W2_RECORD_V1
    )
    assert store.get_search_result("run-1", tenant_id="t1", workspace_id="w1") == _result()
    memory = InMemoryW2Store()
    memory.append_search_result(_result())
    assert json.loads(memory._rows[("search", "t1", "w1", "run-1")])["schema_version"] == SCHEMA_ADAS_W2_RECORD_V1


def test_w2_unknown_version_is_refused(tmp_path: Path) -> None:
    db = tmp_path / "w2.db"
    store = SQLiteW2Store(db)
    store.append_search_result(_result())
    _sql(
        db, "UPDATE adas_w2_records SET payload = replace(payload, ?, ?)", SCHEMA_ADAS_W2_RECORD_V1, "adas_w2_record.v9"
    )
    with pytest.raises(W2RecordSchemaError, match="unsupported W2 record schema version"):
        store.get_search_result("run-1", tenant_id="t1", workspace_id="w1")
    with pytest.raises(W2RecordSchemaError):
        store.append_search_result(_result())


def test_w2_legacy_row_is_read_unchanged_and_reput_rules_hold(tmp_path: Path) -> None:
    db = tmp_path / "w2.db"
    store = SQLiteW2Store(db)
    store.append_search_result(_result())
    _w2_legacy(db)
    before = _sql(db, "SELECT payload FROM adas_w2_records")
    assert store.get_search_result("run-1", tenant_id="t1", workspace_id="w1") == _result()
    store.append_search_result(_result())
    with pytest.raises(AgentDesignArchiveError, match="conflicting search identity"):
        store.append_search_result(_result(detail="other"))
    assert store.get_search_result("run-1", tenant_id="t2", workspace_id="w1") is None
    assert _sql(db, "SELECT payload FROM adas_w2_records") == before


def test_w2_tampered_row_is_refused_and_conflict_unchanged(tmp_path: Path) -> None:
    db = tmp_path / "w2.db"
    store = SQLiteW2Store(db)
    store.append_search_result(_result())
    with pytest.raises(AgentDesignArchiveError, match="conflicting search identity"):
        store.append_search_result(_result(stop_reason="other"))
    _sql(
        db,
        "UPDATE adas_w2_records SET payload = replace(payload, ?, ?)",
        '"status": "completed"',
        '"bogus": 1, "status": "completed"',
    )
    with pytest.raises(ValueError):
        store.get_search_result("run-1", tenant_id="t1", workspace_id="w1")
