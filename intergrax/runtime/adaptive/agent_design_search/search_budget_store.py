# © Artur Czarnecki. All rights reserved.

"""AHS-W5-01: durable per-search envelope declaration and consumption report.

The accounting owner stays the authority; this store only keeps what ADAS reported. The
declaration is written before dispatch, so after a crash the report is rebuilt from the
accounting records; the final report is written once.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from intergrax.runtime.adaptive.agent_design_search.archive import purge_selects, require_archive_read_scope
from intergrax.runtime.adaptive.agent_design_search.data_authorization import (
    AdasDataAuthorization,
    require_run_purge_authorization,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasAccountingRecordsPort,
    AdasAggregateAccountingPort,
    AdasCandidateAccountingPort,
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.search_envelope import (
    AdasBudgetTotals,
    AdasSearchBudgetReport,
    AdasSearchEnvelope,
    AdasStopRecord,
    build_search_budget_report,
)

SCHEMA_ADAS_SEARCH_BUDGET_V1 = "adas_search_budget.v1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS adas_search_budgets (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    accepted_scope_ref TEXT NOT NULL,
    search_run_id TEXT NOT NULL,
    declaration TEXT NOT NULL,
    report TEXT,
    PRIMARY KEY (tenant_id, workspace_id, search_run_id)
);
"""

_KEY = "tenant_id = ? AND workspace_id = ? AND search_run_id = ? AND accepted_scope_ref = ?"


class AdasSearchBudgetStoreError(ValueError):
    """A conflicting write or a record this build does not read."""


@dataclass(frozen=True, slots=True)
class AdasDurableBudgetReport:
    report: AdasSearchBudgetReport
    started_at: datetime
    #: Time consumed: from the declaration to the moment the report was taken.
    elapsed_seconds: float
    #: False: rebuilt from accounting records because the search never stored its final report.
    final: bool


def _key(scope: AdasExperimentScope, search_run_id: str) -> tuple[str, str, str, str]:
    key = (scope.tenant_id, scope.workspace_id, search_run_id, scope.accepted_scope_ref)
    if not all(part.strip() for part in key):
        raise AdasSearchBudgetStoreError("tenant, workspace, scope and search run are required")
    return key


def _dumps(body: dict[str, Any]) -> str:
    return json.dumps(
        {"schema_version": SCHEMA_ADAS_SEARCH_BUDGET_V1, **body},
        sort_keys=True,
        allow_nan=False,
        default=lambda value: value.isoformat(),
    )


def _loads(payload: str) -> dict[str, Any]:
    data = json.loads(payload)
    if not isinstance(data, dict) or data.pop("schema_version", None) != SCHEMA_ADAS_SEARCH_BUDGET_V1:
        raise AdasSearchBudgetStoreError("unsupported search budget record version")
    return data


def _envelope(data: dict[str, Any]) -> AdasSearchEnvelope:
    return AdasSearchEnvelope(**{**data, "deadline_at": datetime.fromisoformat(data["deadline_at"])})


def _report(data: dict[str, Any]) -> AdasSearchBudgetReport:
    totals = data["totals"]
    return AdasSearchBudgetReport(
        **{
            **data,
            "envelope": _envelope(data["envelope"]),
            "totals": None if totals is None else AdasBudgetTotals(**totals),
            "exhausted": tuple(data["exhausted"]),
            "exceeded": tuple(data["exceeded"]),
            "cost_bounded": tuple(data["cost_bounded"]),
            "stops": tuple(
                AdasStopRecord(
                    item["reason"],
                    item["detail"],
                    tuple(item["refused_labels"]),
                    tuple(item["dispatched_labels"]),
                )
                for item in data["stops"]
            ),
        }
    )


class SQLiteAdasSearchBudgetStore:
    def __init__(self, db_path: Path) -> None:
        self.is_durable = str(db_path) != ":memory:"
        self._connection = sqlite3.connect(Path(db_path), isolation_level=None)
        self._connection.executescript(_SCHEMA)

    def close(self) -> None:
        self._connection.close()

    def _row(self, scope: AdasExperimentScope, search_run_id: str) -> tuple[str, str | None] | None:
        return self._connection.execute(
            f"SELECT declaration, report FROM adas_search_budgets WHERE {_KEY}", _key(scope, search_run_id)
        ).fetchone()

    def declare(
        self,
        scope: AdasExperimentScope,
        search_run_id: str,
        envelope: AdasSearchEnvelope,
        *,
        now: datetime,
    ) -> None:
        """Before the first dispatch; another envelope for the same search is refused."""
        tenant_id, workspace_id, run_id, scope_ref = _key(scope, search_run_id)
        self._connection.execute(
            "INSERT OR IGNORE INTO adas_search_budgets VALUES (?, ?, ?, ?, ?, NULL)",
            (tenant_id, workspace_id, scope_ref, run_id, _dumps({"envelope": asdict(envelope), "started_at": now})),
        )
        row = self._row(scope, search_run_id)
        if row is None or _envelope(_loads(row[0])["envelope"]) != envelope:
            raise AdasSearchBudgetStoreError("search run is already declared differently")

    def save_report(
        self,
        scope: AdasExperimentScope,
        search_run_id: str,
        report: AdasSearchBudgetReport,
        *,
        now: datetime,
    ) -> None:
        """Store the final report once; repeating the same report is a no-op."""
        row = self._row(scope, search_run_id)
        if row is None or _envelope(_loads(row[0])["envelope"]) != report.envelope:
            raise AdasSearchBudgetStoreError("report does not match a declared search")
        payload = _dumps({"report": asdict(report), "recorded_at": now})
        self._connection.execute(
            f"UPDATE adas_search_budgets SET report = ? WHERE {_KEY} AND report IS NULL",
            (payload, *_key(scope, search_run_id)),
        )
        stored = self._row(scope, search_run_id)
        if stored is None or stored[1] is None or _report(_loads(stored[1])["report"]) != report:
            raise AdasSearchBudgetStoreError("a different report is already stored for this search run")

    def read(
        self,
        scope: AdasExperimentScope,
        search_run_id: str,
        *,
        accounting: AdasAggregateAccountingPort,
        now: datetime,
    ) -> AdasDurableBudgetReport | None:
        """The stored report, or one rebuilt from the accounting records; ``None`` when undeclared.

        A rebuilt report has no stops and unknown parallelism; amounts the accounting cannot read
        stay unknown.
        """
        row = self._row(scope, search_run_id)
        if row is None:
            return None
        declaration = _loads(row[0])
        started_at = datetime.fromisoformat(declaration["started_at"])
        if row[1] is not None:
            stored = _loads(row[1])
            recorded_at = datetime.fromisoformat(stored["recorded_at"])
            return AdasDurableBudgetReport(
                _report(stored["report"]), started_at, (recorded_at - started_at).total_seconds(), True
            )
        records = bound = usage = candidates = None
        try:
            if isinstance(accounting, AdasCandidateAccountingPort):
                candidates = accounting.read_candidates(scope)
            if isinstance(accounting, AdasAccountingRecordsPort):
                records = accounting.read_records(scope)
                bound = accounting.read_limits(scope)
                usage = accounting.read_usage(scope)
        except Exception:
            records = bound = usage = candidates = None
        prefix = f"{search_run_id}:"
        report = build_search_budget_report(
            _envelope(declaration["envelope"]),
            records=records,
            bound_limits=bound,
            usage=usage,
            now=now,
            candidates_admitted=candidates,
            peak_parallelism=None,
            dispatched=sum(1 for item in records or () if item.arm and item.execution_id.startswith(prefix)),
            stops=(),
            search_run_id=search_run_id,
        )
        return AdasDurableBudgetReport(report, started_at, (now - started_at).total_seconds(), False)

    def unreported_search_runs(self, *, tenant_id: str, workspace_id: str) -> dict[str, datetime]:
        """Declared runs without a final report, with their deadline."""
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        rows = self._connection.execute(
            "SELECT search_run_id, declaration FROM adas_search_budgets "
            "WHERE tenant_id = ? AND workspace_id = ? AND report IS NULL",
            (tenant_id, workspace_id),
        ).fetchall()
        return {run_id: _envelope(_loads(declaration)["envelope"]).deadline_at for run_id, declaration in rows}

    def purge_scope(
        self,
        tenant_id: str,
        workspace_id: str,
        *,
        authorization: AdasDataAuthorization,
        held_search_run_ids: frozenset[str] = frozenset(),
        only_search_run_ids: frozenset[str] | None = None,
    ) -> int:
        """Remove ADAS's own budget reports; the accounting owner's records are not touched."""
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        require_run_purge_authorization(
            authorization,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            only_search_run_ids=only_search_run_ids,
        )
        scope = (tenant_id, workspace_id)
        connection = self._connection
        connection.execute("PRAGMA secure_delete = ON")
        connection.execute("BEGIN IMMEDIATE")
        try:
            runs = connection.execute(
                "SELECT search_run_id FROM adas_search_budgets WHERE tenant_id = ? AND workspace_id = ?", scope
            ).fetchall()
            removed = 0
            for (run_id,) in runs:
                if purge_selects(run_id, held_search_run_ids, only_search_run_ids):
                    removed += connection.execute(
                        "DELETE FROM adas_search_budgets "
                        "WHERE tenant_id = ? AND workspace_id = ? AND search_run_id = ?",
                        (*scope, run_id),
                    ).rowcount
            connection.execute("COMMIT")
        finally:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
        return removed
