# © Artur Czarnecki. All rights reserved.

"""SQLite-backed durable aggregate accounting behind ``AdasAggregateAccountingPort`` (AHE-W5-01).

It records what the canonical owners reconciled and grants nothing: limits come from the
authorized objective, and ``AdasExperimentBudgetGuard`` still decides admission. A reservation
is charged from the moment it is written until it is settled, so a crash never frees budget.
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasAggregateUsage,
    AdasBudgetRefusal,
    AdasExperimentLimits,
    AdasExperimentScope,
    AdasReservationRecord,
    is_known_amount,
)

# Store container version kept in ``PRAGMA user_version`` (as in the experience consent registry). The tables carry
# no payload column to version, so the database file is versioned. A database created before the version existed
# reports 0 and has this table shape (the candidate-limit columns are added by ``_migrate``): it is adopted as
# version 1. Any other value is refused.
SCHEMA_ADAS_AGGREGATE_ACCOUNTING_STORE_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS adas_budget_scopes (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    accepted_scope_ref TEXT NOT NULL,
    max_executions INTEGER NOT NULL,
    token_allowance REAL NOT NULL,
    monetary_allowance REAL NOT NULL,
    deadline_at TEXT NOT NULL,
    max_candidates INTEGER,
    PRIMARY KEY (tenant_id, workspace_id, accepted_scope_ref)
);

CREATE TABLE IF NOT EXISTS adas_budget_executions (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    accepted_scope_ref TEXT NOT NULL,
    execution_id TEXT NOT NULL,
    reserved_tokens REAL NOT NULL,
    reserved_monetary REAL NOT NULL,
    settled INTEGER NOT NULL DEFAULT 0,
    actual_tokens REAL,
    actual_monetary REAL,
    candidate INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant_id, workspace_id, accepted_scope_ref, execution_id)
);
"""

_SCOPE_FILTER = "tenant_id = ? AND workspace_id = ? AND accepted_scope_ref = ?"


class AdasAccountingError(ValueError):
    """The requested accounting write contradicts what is already recorded."""


class AdasAccountingRefused(AdasAccountingError):
    """The reservation does not fit the authorized limits; nothing was written."""

    def __init__(self, refusal: AdasBudgetRefusal) -> None:
        super().__init__(refusal.value)
        self.refusal = refusal


def _scope_key(scope: AdasExperimentScope) -> tuple[str, str, str]:
    key = (scope.tenant_id, scope.workspace_id, scope.accepted_scope_ref)
    if not all(part.strip() for part in key):
        raise AdasAccountingError("tenant, workspace and accepted scope are required")
    return key


class SQLiteAdasAggregateAccounting:
    """Restart-safe reserve and settle accounting of one or more experiment scopes."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._connection: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._connection is None:
            connection = sqlite3.connect(self._db_path, isolation_level=None)
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, SCHEMA_ADAS_AGGREGATE_ACCOUNTING_STORE_VERSION):
                connection.close()
                raise AdasAccountingError(
                    f"unsupported aggregate accounting store version {version!r}; "
                    f"expected {SCHEMA_ADAS_AGGREGATE_ACCOUNTING_STORE_VERSION!r}"
                )
            connection.row_factory = sqlite3.Row
            connection.executescript(_SCHEMA)
            self._migrate(connection)
            connection.execute(f"PRAGMA user_version = {SCHEMA_ADAS_AGGREGATE_ACCOUNTING_STORE_VERSION}")
            self._connection = connection
        return self._connection

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Databases created before the candidate limit gain its columns; nothing else changes."""
        for table, column, ddl in (
            ("adas_budget_scopes", "max_candidates", "max_candidates INTEGER"),
            ("adas_budget_executions", "candidate", "candidate INTEGER NOT NULL DEFAULT 0"),
        ):
            columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            if column not in columns:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> SQLiteAdasAggregateAccounting:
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

    def open_scope(self, scope: AdasExperimentScope, limits: AdasExperimentLimits) -> None:
        """Bind the authorized limits once; reopening with other limits is refused."""
        key = _scope_key(scope)
        values = (
            limits.max_executions,
            float(limits.token_allowance),
            float(limits.monetary_allowance),
            limits.deadline_at.isoformat(),
        )
        with self._write() as conn:
            row = conn.execute(
                "SELECT max_executions, token_allowance, monetary_allowance, deadline_at "
                f"FROM adas_budget_scopes WHERE {_SCOPE_FILTER}",
                key,
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO adas_budget_scopes "
                    "(tenant_id, workspace_id, accepted_scope_ref, max_executions, token_allowance, "
                    "monetary_allowance, deadline_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    key + values,
                )
            elif tuple(row) != values:
                raise AdasAccountingError("scope is already bound to different limits")

    def bind_candidate_limit(self, scope: AdasExperimentScope, max_candidates: int) -> None:
        """Bind the candidate limit of an opened scope once; another value is refused."""
        key = _scope_key(scope)
        if type(max_candidates) is not int or max_candidates < 0:
            raise AdasAccountingError("max_candidates must be a non-negative integer")
        with self._write() as conn:
            row = conn.execute(f"SELECT max_candidates FROM adas_budget_scopes WHERE {_SCOPE_FILTER}", key).fetchone()
            if row is None:
                raise AdasAccountingRefused(AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE)
            if row["max_candidates"] is None:
                conn.execute(
                    f"UPDATE adas_budget_scopes SET max_candidates = ? WHERE {_SCOPE_FILTER}",
                    (max_candidates, *key),
                )
            elif row["max_candidates"] != max_candidates:
                raise AdasAccountingError("scope is already bound to a different candidate limit")

    def read_candidates(self, scope: AdasExperimentScope) -> int | None:
        """Candidate reservations of the scope; ``None`` when it was never opened."""
        key = _scope_key(scope)
        conn = self._connect()
        if conn.execute(f"SELECT 1 FROM adas_budget_scopes WHERE {_SCOPE_FILTER}", key).fetchone() is None:
            return None
        row = conn.execute(
            f"SELECT COUNT(*) AS n FROM adas_budget_executions WHERE {_SCOPE_FILTER} AND candidate = 1", key
        ).fetchone()
        return int(row["n"])

    def reserve(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
    ) -> None:
        """Atomically charge the upper bound of one execution before it is dispatched.

        An ``execution_id`` is accepted once, so a retry or a second caller never gets a
        second admission for it.
        """
        self._reserve(scope, execution_id, tokens=tokens, monetary=monetary, now=now, candidate=False)

    def reserve_candidate(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
    ) -> None:
        """``reserve`` that also takes one slot of the durable candidate limit, in one transaction.

        A scope whose candidate limit was never bound is unknown accounting and refuses.
        """
        self._reserve(scope, execution_id, tokens=tokens, monetary=monetary, now=now, candidate=True)

    def _reserve(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
        candidate: bool,
    ) -> None:
        key = _scope_key(scope)
        if not execution_id.strip():
            raise AdasAccountingError("execution_id is required")
        if not is_known_amount(tokens) or not is_known_amount(monetary):
            raise AdasAccountingRefused(AdasBudgetRefusal.ACCOUNTING_UNKNOWN)
        with self._write() as conn:
            limits = conn.execute(f"SELECT * FROM adas_budget_scopes WHERE {_SCOPE_FILTER}", key).fetchone()
            if limits is None:
                raise AdasAccountingRefused(AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE)
            duplicate = conn.execute(
                f"SELECT 1 FROM adas_budget_executions WHERE {_SCOPE_FILTER} AND execution_id = ?",
                (*key, execution_id),
            ).fetchone()
            if duplicate is not None:
                raise AdasAccountingError("execution is already accounted")
            used = self._usage(conn, key)
            if used.executions is None or used.tokens is None or used.monetary is None:
                raise AdasAccountingRefused(AdasBudgetRefusal.ACCOUNTING_UNKNOWN)
            if now >= datetime.fromisoformat(limits["deadline_at"]):
                raise AdasAccountingRefused(AdasBudgetRefusal.DEADLINE_EXCEEDED)
            if used.executions >= limits["max_executions"]:
                raise AdasAccountingRefused(AdasBudgetRefusal.EXECUTIONS_EXHAUSTED)
            # A spent allowance refuses even a zero reservation, as the budget guard does.
            token_allowance = limits["token_allowance"]
            if used.tokens >= token_allowance or used.tokens + tokens > token_allowance:
                raise AdasAccountingRefused(AdasBudgetRefusal.TOKENS_EXHAUSTED)
            monetary_allowance = limits["monetary_allowance"]
            if used.monetary >= monetary_allowance or used.monetary + monetary > monetary_allowance:
                raise AdasAccountingRefused(AdasBudgetRefusal.COST_EXHAUSTED)
            if candidate:
                if limits["max_candidates"] is None:
                    raise AdasAccountingRefused(AdasBudgetRefusal.ACCOUNTING_UNKNOWN)
                taken = conn.execute(
                    f"SELECT COUNT(*) AS n FROM adas_budget_executions WHERE {_SCOPE_FILTER} AND candidate = 1",
                    key,
                ).fetchone()["n"]
                if taken >= limits["max_candidates"]:
                    raise AdasAccountingRefused(AdasBudgetRefusal.CANDIDATES_EXHAUSTED)
            conn.execute(
                "INSERT INTO adas_budget_executions "
                "(tenant_id, workspace_id, accepted_scope_ref, execution_id, reserved_tokens, reserved_monetary, "
                "candidate) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (*key, execution_id, float(tokens), float(monetary), int(candidate)),
            )

    def settle(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float | None,
        monetary: float | None,
    ) -> None:
        """Record the reconciled consumption; ``None`` is unknown and blocks the scope until known.

        Overshoot is recorded as it happened. A known amount is final; repeating it is a no-op.
        """
        key = _scope_key(scope)
        for amount in (tokens, monetary):
            if amount is not None and not is_known_amount(amount):
                raise AdasAccountingError("amounts must be finite and non-negative")
        with self._write() as conn:
            row = conn.execute(
                "SELECT settled, actual_tokens, actual_monetary FROM adas_budget_executions "
                f"WHERE {_SCOPE_FILTER} AND execution_id = ?",
                (*key, execution_id),
            ).fetchone()
            if row is None:
                raise AdasAccountingError("execution was not reserved in this scope")
            if row["settled"]:
                for recorded, amount in ((row["actual_tokens"], tokens), (row["actual_monetary"], monetary)):
                    if recorded is not None and recorded != amount:
                        raise AdasAccountingError("conflicting settlement")
            conn.execute(
                "UPDATE adas_budget_executions SET settled = 1, actual_tokens = ?, actual_monetary = ? "
                f"WHERE {_SCOPE_FILTER} AND execution_id = ?",
                (tokens, monetary, *key, execution_id),
            )

    def read_usage(self, scope: AdasExperimentScope) -> AdasAggregateUsage:
        """A scope that was never opened is unknown, not empty."""
        key = _scope_key(scope)
        conn = self._connect()
        if conn.execute(f"SELECT 1 FROM adas_budget_scopes WHERE {_SCOPE_FILTER}", key).fetchone() is None:
            return AdasAggregateUsage(None, None, None)
        return self._usage(conn, key)

    def read_records(self, scope: AdasExperimentScope) -> tuple[AdasReservationRecord, ...] | None:
        """Every reservation of the scope in admission order; ``None`` when the scope was never opened."""
        key = _scope_key(scope)
        conn = self._connect()
        if conn.execute(f"SELECT 1 FROM adas_budget_scopes WHERE {_SCOPE_FILTER}", key).fetchone() is None:
            return None
        rows = conn.execute(
            f"SELECT * FROM adas_budget_executions WHERE {_SCOPE_FILTER} ORDER BY rowid",
            key,
        ).fetchall()
        return tuple(
            AdasReservationRecord(
                execution_id=row["execution_id"],
                reserved_tokens=row["reserved_tokens"],
                reserved_monetary=row["reserved_monetary"],
                settled=bool(row["settled"]),
                actual_tokens=row["actual_tokens"],
                actual_monetary=row["actual_monetary"],
                candidate=bool(row["candidate"]),
            )
            for row in rows
        )

    def read_limits(self, scope: AdasExperimentScope) -> AdasExperimentLimits | None:
        """The limits bound to the scope when it was opened; ``None`` when it never was."""
        key = _scope_key(scope)
        row = (
            self._connect()
            .execute(
                "SELECT max_executions, token_allowance, monetary_allowance, deadline_at "
                f"FROM adas_budget_scopes WHERE {_SCOPE_FILTER}",
                key,
            )
            .fetchone()
        )
        if row is None:
            return None
        return AdasExperimentLimits(
            max_executions=row["max_executions"],
            token_allowance=row["token_allowance"],
            monetary_allowance=row["monetary_allowance"],
            deadline_at=datetime.fromisoformat(row["deadline_at"]),
        )

    @staticmethod
    def _usage(conn: sqlite3.Connection, key: tuple[str, str, str]) -> AdasAggregateUsage:
        rows = conn.execute(f"SELECT * FROM adas_budget_executions WHERE {_SCOPE_FILTER}", key).fetchall()

        def total(reserved: str, actual: str) -> float | None:
            amounts = [row[actual] if row["settled"] else row[reserved] for row in rows]
            if any(amount is None for amount in amounts):
                return None
            return math.fsum(amounts)

        return AdasAggregateUsage(
            executions=len(rows),
            tokens=total("reserved_tokens", "actual_tokens"),
            monetary=total("reserved_monetary", "actual_monetary"),
        )
