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
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import (
    AdasStopReason,
    AdasTrialObservation,
)
from intergrax.runtime.adaptive.agent_design_search.archive import purge_selects, require_archive_read_scope
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvaluationResult,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.data_authorization import (
    AdasDataAuthorization,
    require_run_purge_authorization,
)
from intergrax.runtime.adaptive.agent_design_search.economic_evaluation import (
    AdasBenefitInterval,
    AdasEconomicEvaluation,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_allocation import (
    AdasAllocation,
    AdasValueJustification,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.resource_economics import AdasEconomicReport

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

CREATE TABLE IF NOT EXISTS adas_allocations (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    accepted_scope_ref TEXT NOT NULL,
    search_run_id TEXT NOT NULL,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS adas_economic_evaluations (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    accepted_scope_ref TEXT NOT NULL,
    search_run_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, accepted_scope_ref, search_run_id)
);
"""

_SCOPE_FILTER = "tenant_id = ? AND workspace_id = ? AND accepted_scope_ref = ?"
_RUN_TABLES = ("adas_economic_reports", "adas_allocations", "adas_economic_evaluations")

SCHEMA_ADAS_TRIAL_JOURNAL_V1 = "adas_trial_journal.v1"


class AdasTrialJournalSchemaError(ValueError):
    """A stored trial or economic report carries a schema version this build does not read."""


def _scope_key(scope: AdasExperimentScope) -> tuple[str, str, str]:
    return scope.tenant_id, scope.workspace_id, scope.accepted_scope_ref


def _dumps(payload: dict[str, Any]) -> str:
    """Stored form: the body plus the ``schema_version`` key."""
    return json.dumps({"schema_version": SCHEMA_ADAS_TRIAL_JOURNAL_V1, **payload}, sort_keys=True, allow_nan=False)


def _body(payload: str) -> dict[str, Any]:
    """The body of a stored payload; an unknown version is refused (fail closed).

    A payload with no ``schema_version`` key is a row written before versioning: it is read as it is and is
    never rewritten by a read.
    """
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise AdasTrialJournalSchemaError("stored payload is not a JSON object")
    if "schema_version" not in data:
        return data
    version = data.pop("schema_version")
    if version != SCHEMA_ADAS_TRIAL_JOURNAL_V1:
        raise AdasTrialJournalSchemaError(
            f"unsupported trial journal schema version {version!r}; expected {SCHEMA_ADAS_TRIAL_JOURNAL_V1!r}"
        )
    return data


def _trial_payload(trial: AdasTrialObservation) -> str:
    payload = asdict(replace(trial, evaluation=None))
    if trial.evaluation is not None:
        payload["evaluation"] = trial.evaluation.model_dump(mode="json")
    if trial.selection_outcome is not None:
        payload["selection_outcome"] = trial.selection_outcome.value
    return _dumps(payload)


def _trial(payload: str) -> AdasTrialObservation:
    data = _body(payload)
    if data["evaluation"] is not None:
        data["evaluation"] = AgentCandidateEvaluationResult.model_validate(data["evaluation"])
    if data["selection_outcome"] is not None:
        data["selection_outcome"] = SearchSelectionOutcome(data["selection_outcome"])
    return AdasTrialObservation(**data)


def _economic_report(data: dict[str, Any]) -> AdasEconomicReport:
    return AdasEconomicReport(**{**data, "execution_ids": tuple(data["execution_ids"])})


def _evaluation_record(payload: str) -> AdasEconomicEvaluation:
    data = _body(payload)
    for name in ("quality_gain", "saving_per_task"):
        if data[name] is not None:
            data[name] = AdasBenefitInterval(**data[name])
    data["baseline"] = _economic_report(data["baseline"])
    data["selected"] = _economic_report(data["selected"])
    return AdasEconomicEvaluation(**data)


class SQLiteAdasTrialJournal:
    """Restart-safe ``AdasTrialHistoryPort`` and economic report store."""

    @property
    def is_durable(self) -> bool:
        return str(self._db_path) != ":memory:"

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
        body = json.loads(payload)
        body.pop("schema_version")
        with self._write() as conn:
            row = conn.execute(
                f"SELECT payload FROM adas_economic_reports WHERE {_SCOPE_FILTER} AND search_run_id = ?",
                key,
            ).fetchone()
            if row is None:
                conn.execute("INSERT INTO adas_economic_reports VALUES (?, ?, ?, ?, ?)", (*key, payload))
            elif _body(row[0]) != body:
                raise ValueError("a different economic report is already stored for this search run")

    def economics(self, scope: AdasExperimentScope) -> tuple[tuple[str, AdasEconomicReport], ...]:
        rows = self._connect().execute(
            f"SELECT search_run_id, payload FROM adas_economic_reports WHERE {_SCOPE_FILTER} ORDER BY rowid",
            _scope_key(scope),
        )
        reports: list[tuple[str, AdasEconomicReport]] = []
        for search_run_id, payload in rows.fetchall():
            data = _body(payload)
            data["execution_ids"] = tuple(data["execution_ids"])
            reports.append((search_run_id, AdasEconomicReport(**data)))
        return tuple(reports)

    def economics_sink(self, scope: AdasExperimentScope) -> Callable[[str, AdasEconomicReport], None]:
        """``AdasEconomicsSettings.sink`` bound to one experiment scope."""

        def sink(search_run_id: str, report: AdasEconomicReport) -> None:
            self.record_economics(scope, search_run_id, report)

        return sink

    def record_allocation(self, scope: AdasExperimentScope, search_run_id: str, allocation: AdasAllocation) -> None:
        """Append one allocation decision with its inputs and stop reason; nothing is replaced."""
        payload = asdict(allocation)
        payload["stop_reason"] = None if allocation.stop_reason is None else allocation.stop_reason.value
        with self._write() as conn:
            conn.execute(
                "INSERT INTO adas_allocations VALUES (?, ?, ?, ?, ?)",
                (*_scope_key(scope), search_run_id, _dumps(payload)),
            )

    def allocations(self, scope: AdasExperimentScope, search_run_id: str) -> tuple[AdasAllocation, ...]:
        rows = self._connect().execute(
            f"SELECT payload FROM adas_allocations WHERE {_SCOPE_FILTER} AND search_run_id = ? ORDER BY rowid",
            (*_scope_key(scope), search_run_id),
        )
        result: list[AdasAllocation] = []
        for (payload,) in rows.fetchall():
            data = _body(payload)
            reason = data["stop_reason"]
            result.append(
                AdasAllocation(
                    justifications=tuple(AdasValueJustification(**item) for item in data["justifications"]),
                    stop_reason=None if reason is None else AdasStopReason(reason),
                    detail=data["detail"],
                )
            )
        return tuple(result)

    def record_economic_evaluation(
        self, scope: AdasExperimentScope, search_run_id: str, evaluation: AdasEconomicEvaluation
    ) -> None:
        """Store once per search run; a different evaluation is refused."""
        key = (*_scope_key(scope), search_run_id)
        payload = _dumps(asdict(evaluation))
        with self._write() as conn:
            row = conn.execute(
                f"SELECT payload FROM adas_economic_evaluations WHERE {_SCOPE_FILTER} AND search_run_id = ?",
                key,
            ).fetchone()
            if row is None:
                conn.execute("INSERT INTO adas_economic_evaluations VALUES (?, ?, ?, ?, ?)", (*key, payload))
            elif _evaluation_record(row[0]) != evaluation:
                raise ValueError("a different economic evaluation is already stored for this search run")

    def economic_evaluation(self, scope: AdasExperimentScope, search_run_id: str) -> AdasEconomicEvaluation | None:
        row = (
            self._connect()
            .execute(
                f"SELECT payload FROM adas_economic_evaluations WHERE {_SCOPE_FILTER} AND search_run_id = ?",
                (*_scope_key(scope), search_run_id),
            )
            .fetchone()
        )
        return None if row is None else _evaluation_record(row[0])

    def purge_scope(
        self,
        tenant_id: str,
        workspace_id: str,
        *,
        authorization: AdasDataAuthorization,
        held_search_run_ids: frozenset[str] = frozenset(),
        only_search_run_ids: frozenset[str] | None = None,
        held_candidate_ids: frozenset[str] | None = None,
        only_candidate_ids: frozenset[str] | None = None,
    ) -> int:
        """Remove trials, allocations, economic reports and evaluations of one tenant and workspace.

        Trials name a candidate and no run. A purge limited to some runs removes only the trials of
        ``only_candidate_ids``. With held runs and no ``held_candidate_ids`` every trial is kept.
        """
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        require_run_purge_authorization(
            authorization,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            only_search_run_ids=only_search_run_ids,
        )
        scope = (tenant_id, workspace_id)
        where = " WHERE tenant_id = ? AND workspace_id = ?"
        limited = only_search_run_ids is not None or only_candidate_ids is not None
        conn = self._connect()
        conn.execute("PRAGMA secure_delete = ON")
        removed = 0
        with self._write() as conn:
            for table in _RUN_TABLES:
                runs = conn.execute(f"SELECT DISTINCT search_run_id FROM {table}{where}", scope).fetchall()
                for (run_id,) in runs:
                    if purge_selects(run_id, held_search_run_ids, only_search_run_ids):
                        removed += conn.execute(
                            f"DELETE FROM {table}{where} AND search_run_id = ?", (*scope, run_id)
                        ).rowcount
            if held_candidate_ids is None and held_search_run_ids:
                return removed
            kept = held_candidate_ids or frozenset()
            candidates = conn.execute(f"SELECT DISTINCT candidate_id FROM adas_trials{where}", scope).fetchall()
            for (candidate_id,) in candidates:
                if candidate_id in kept or (limited and candidate_id not in (only_candidate_ids or ())):
                    continue
                removed += conn.execute(
                    f"DELETE FROM adas_trials{where} AND candidate_id = ?", (*scope, candidate_id)
                ).rowcount
        return removed
