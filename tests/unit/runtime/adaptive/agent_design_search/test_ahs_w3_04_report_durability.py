# © Artur Czarnecki. All rights reserved.

"""AHS-W3-04: the per-run report survives a restart, is scoped and refuses tampering."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from intergrax.contracts.evaluation_contracts import EvalContractError
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    DurableReportStoreRequired,
    InMemorySelectionReportStore,
    SearchRunReport,
    SelectionReportSchemaError,
    SQLiteSelectionReportStore,
    with_search_run_status,
)
from intergrax.runtime.adaptive.agent_design_search.shared_selection import (
    SelectionRunScope,
    UnevaluatedCandidate,
    persist_search_run_report,
    select_search_run,
)
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w3_04_selection_robustness import TUNING

pytestmark = pytest.mark.unit


def _report(workspace_id: str = "ws-a") -> SearchRunReport:
    return select_search_run(
        scope=SelectionRunScope(
            tenant_id="tenant-a", workspace_id=workspace_id, search_run_id="run-1", objective_id="obj"
        ),
        dataset=TUNING,
        baseline=None,
        candidates=(),
        unevaluated=(UnevaluatedCandidate("gated-out", ("duplicate",)),),
    ).report


def test_report_is_read_back_after_a_restart_in_its_own_scope(tmp_path: Path) -> None:
    db = tmp_path / "reports.db"
    persist_search_run_report(SQLiteSelectionReportStore(db), _report())

    reopened = SQLiteSelectionReportStore(db)

    assert reopened.get_run("tenant-a", "ws-a", "run-1") == _report()
    assert reopened.get_run("tenant-a", "ws-b", "run-1") is None
    assert reopened.get_run("tenant-b", "ws-a", "run-1") is None


@pytest.mark.parametrize("durable", [True, False])
def test_report_is_write_once(tmp_path: Path, durable: bool) -> None:
    store = SQLiteSelectionReportStore(tmp_path / "r.db") if durable else InMemorySelectionReportStore()
    store.put_run(_report())
    store.put_run(_report())

    with pytest.raises(ValueError, match="different search run report"):
        store.put_run(with_search_run_status(_report(), "cancelled"))


def test_production_mode_refuses_a_volatile_store() -> None:
    store = InMemorySelectionReportStore()

    with pytest.raises(DurableReportStoreRequired):
        persist_search_run_report(store, _report())
    assert store.get_run("tenant-a", "ws-a", "run-1") is None


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("duplicate", "forged", EvalContractError),
        ("adas_search_run_report.v1", "adas_search_run_report.v9", SelectionReportSchemaError),
    ],
)
def test_a_tampered_or_unknown_row_is_refused(tmp_path: Path, old: str, new: str, error: type[Exception]) -> None:
    db = tmp_path / "reports.db"
    store = SQLiteSelectionReportStore(db)
    store.put_run(_report())
    conn = sqlite3.connect(db)
    conn.execute("UPDATE adas_search_run_reports SET payload = replace(payload, ?, ?)", (old, new))
    conn.commit()
    conn.close()

    with pytest.raises(error):
        store.get_run("tenant-a", "ws-a", "run-1")
