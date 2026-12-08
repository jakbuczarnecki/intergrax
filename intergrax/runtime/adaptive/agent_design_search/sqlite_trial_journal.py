# © Artur Czarnecki. All rights reserved.

"""Durable trial history and economic reports of ADAS experiment scopes.

``history`` and ``record`` serve the W5 stopping rules across restarts; ``economics_sink``
keeps the cost-per-verified-success report of each search run. Unmeasured amounts are stored
as null and read back as unknown. A trial keeps its first position when it is replaced, and a
stored economic report is never overwritten.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import AdasTrialObservation
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvaluationResult,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.resource_economics import AdasEconomicReport
from intergrax.utils import attribute_access

_SCHEMA = """
CREATE TABLE IF NOT EXISTS adas_trials (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    accepted_scope_ref TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, accepted_scope_ref, candidate_id)
);

CREATE TABLE IF NOT EXISTS adas_economic_reports (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    accepted_scope_ref TEXT NOT NULL,
    search_run_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, accepted_scope_ref, search_run_id)
);
"""

_SCOPE_FILTER = "tenant_id = ? AND workspace_id = ? AND accepted_scope_ref = ?"


def _scope_key(scope: AdasExperimentScope) -> tuple[str, str, str]:
    return scope.tenant_id, scope.workspace_id, scope.accepted_scope_ref


def _dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, allow_nan=False)


def _trial_payload(trial: AdasTrialObservation) -> str:
    payload = {name: attribute_access.optional(trial, name) for name in trial.__dataclass_fields__}
    if trial.evaluation is not None:
        payload["evaluation"] = trial.evaluation.model_dump(mode="json")
    if trial.selection_outcome is not None:
        payload["selection_outcome"] = trial.selection_outcome.value
    return _dumps(payload)


def _trial(payload: str) -> AdasTrialObservation:
    data = json.loads(payload)
    if data["evaluation"] is not None:
        data["evaluation"] = AgentCandidateEvaluationResult.model_validate(data["evaluation"])
    if data["selection_outcome"] is not None:
        data["selection_outcome"] = SearchSelectionOutcome(data["selection_outcome"])
    return AdasTrialObservation(**data)


class SQLiteAdasTrialJournal:
    """Restart-safe ``AdasTrialHistoryPort`` and economic report store."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._connection: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._connection is None:
            self._connection = sqlite3.connect(self._db_path, isolation_level=None)
            self._connection.executescript(_SCHEMA)
        return self._connection

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> SQLiteAdasTrialJournal:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.execute("COMMIT")
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")

    def history(self, scope: AdasExperimentScope) -> tuple[AdasTrialObservation, ...]:
        rows = self._connect().execute(
            f"SELECT payload FROM adas_trials WHERE {_SCOPE_FILTER} ORDER BY rowid",
            _scope_key(scope),
        )
        return tuple(_trial(payload) for (payload,) in rows.fetchall())

    def record(self, scope: AdasExperimentScope, observation: AdasTrialObservation) -> None:
        with self._write() as conn:
            conn.execute(
                "INSERT INTO adas_trials VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT (tenant_id, workspace_id, accepted_scope_ref, candidate_id) "
                "DO UPDATE SET payload = excluded.payload",
                (*_scope_key(scope), observation.candidate_id, _trial_payload(observation)),
            )

    def record_economics(self, scope: AdasExperimentScope, search_run_id: str, report: AdasEconomicReport) -> None:
        key = (*_scope_key(scope), search_run_id)
        payload = _dumps(asdict(report))
        with self._write() as conn:
            row = conn.execute(
                f"SELECT payload FROM adas_economic_reports WHERE {_SCOPE_FILTER} AND search_run_id = ?",
                key,
            ).fetchone()
            if row is None:
                conn.execute("INSERT INTO adas_economic_reports VALUES (?, ?, ?, ?, ?)", (*key, payload))
            elif row[0] != payload:
                raise ValueError("a different economic report is already stored for this search run")

    def economics(self, scope: AdasExperimentScope) -> tuple[tuple[str, AdasEconomicReport], ...]:
        rows = self._connect().execute(
            f"SELECT search_run_id, payload FROM adas_economic_reports WHERE {_SCOPE_FILTER} ORDER BY rowid",
            _scope_key(scope),
        )
        reports: list[tuple[str, AdasEconomicReport]] = []
        for search_run_id, payload in rows.fetchall():
            data = json.loads(payload)
            data["execution_ids"] = tuple(data["execution_ids"])
            reports.append((search_run_id, AdasEconomicReport(**data)))
        return tuple(reports)

    def economics_sink(self, scope: AdasExperimentScope) -> Callable[[str, AdasEconomicReport], None]:
        """``AdasEconomicsSettings.sink`` bound to one experiment scope."""

        def sink(search_run_id: str, report: AdasEconomicReport) -> None:
            self.record_economics(scope, search_run_id, report)

        return sink
