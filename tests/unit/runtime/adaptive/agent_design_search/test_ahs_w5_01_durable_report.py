# © Artur Czarnecki. All rights reserved.

"""AHS-W5-01: the per-search envelope report survives a restart and counts arms in flight."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasExperimentLimits,
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.search_budget_store import (
    AdasSearchBudgetStoreError,
    SQLiteAdasSearchBudgetStore,
)
from intergrax.runtime.adaptive.agent_design_search.search_envelope import AdasSearchEnvelope
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    SQLiteAdasAggregateAccounting,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = AdasExperimentScope("tenant-a", "ws-a", "scope-1")
LIMITS = AdasExperimentLimits(4, 1_000.0, 10.0, NOW + timedelta(hours=1))
ENVELOPE = AdasSearchEnvelope(1_000.0, 10.0, LIMITS.deadline_at, 2, 4, 3)


def _open(tmp_path: Path) -> SQLiteAdasAggregateAccounting:
    accounting = SQLiteAdasAggregateAccounting(tmp_path / "accounting.db")
    accounting.open_scope(SCOPE, LIMITS)
    accounting.bind_candidate_limit(SCOPE, 3)
    return accounting


def test_report_is_rebuilt_after_restart_with_the_arm_in_flight(tmp_path: Path) -> None:
    accounting = _open(tmp_path)
    store = SQLiteAdasSearchBudgetStore(tmp_path / "reports.db")
    store.declare(SCOPE, "run-1", ENVELOPE, now=NOW)
    accounting.reserve_candidate(SCOPE, "run-1:c1", tokens=200.0, monetary=2.0, now=NOW)
    accounting.close()
    store.close()

    reopened = SQLiteAdasSearchBudgetStore(tmp_path / "reports.db")
    with SQLiteAdasAggregateAccounting(tmp_path / "accounting.db") as again:
        durable = reopened.read(SCOPE, "run-1", accounting=again, now=NOW + timedelta(seconds=30))
    reopened.close()

    assert durable is not None and not durable.final
    assert durable.elapsed_seconds == 30.0
    assert durable.report.charged_tokens == 200.0
    assert durable.report.candidates_admitted == 1
    assert durable.report.peak_parallelism is None
    assert durable.report.totals is not None and durable.report.totals.in_flight == 1


def test_final_report_is_written_once_and_scoped(tmp_path: Path) -> None:
    accounting = _open(tmp_path)
    store = SQLiteAdasSearchBudgetStore(tmp_path / "reports.db")
    store.declare(SCOPE, "run-1", ENVELOPE, now=NOW)
    rebuilt = store.read(SCOPE, "run-1", accounting=accounting, now=NOW)
    assert rebuilt is not None
    store.save_report(SCOPE, "run-1", rebuilt.report, now=NOW)
    stored = store.read(SCOPE, "run-1", accounting=accounting, now=NOW)
    assert stored is not None and stored.final and stored.report == rebuilt.report

    foreign = AdasExperimentScope("tenant-b", "ws-a", "scope-1")
    assert store.read(foreign, "run-1", accounting=accounting, now=NOW) is None
    with pytest.raises(AdasSearchBudgetStoreError):
        store.declare(SCOPE, "run-1", AdasSearchEnvelope(2_000.0, 10.0, LIMITS.deadline_at, 2, 4, 3), now=NOW)
    accounting.close()
    store.close()
