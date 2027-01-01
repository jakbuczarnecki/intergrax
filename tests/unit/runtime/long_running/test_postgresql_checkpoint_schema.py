# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Configured schema of the PostgreSQL checkpoint stores, without a live server."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import pytest
from intergrax.integrations.providers.relational_store.postgresql.config import (
    PostgreSQLIntegrationConfig,
)
from intergrax.integrations.providers.relational_store.postgresql.session import (
    PostgreSQLConnectionProvider,
)
from intergrax.runtime.execution.decision_artifact_payload_codec import (
    DecisionArtifactPayloadCodecRegistry,
)
from intergrax.runtime.long_running.postgresql_task_checkpoint_store import (
    PostgreSQLTaskCheckpointStore,
    PostgreSQLUnreadPublicRowsError,
)
from intergrax.runtime.persistence.postgresql_opens import (
    open_postgresql_decision_checkpoint_store,
    open_postgresql_task_checkpoint_store,
)

pytest.importorskip("psycopg")

pytestmark = pytest.mark.unit


class _Cursor:
    def __init__(self, row: dict[str, Any] | None = None, rows: Sequence[dict[str, Any]] = ()) -> None:
        self._row = row
        self._rows = list(rows)
        self.rowcount = 0

    def fetchone(self) -> dict[str, Any] | None:
        return self._row

    def fetchall(self) -> list[dict[str, Any]]:
        return self._rows


class _Database:
    """One connection answering the catalog questions about schemas and checkpoint tables."""

    def __init__(
        self,
        *,
        schemas: Sequence[str] = (),
        tables: Sequence[str] = (),
        public_rows: bool = False,
        rows_in: Sequence[str] = (),
        public_usage: bool = True,
        unselectable: Sequence[str] = (),
    ) -> None:
        self.public_usage = public_usage
        self.unselectable = set(unselectable)
        self.schemas = {"public", *schemas}
        self.tables = set(tables)
        self.rows_in = set(rows_in) | ({"task_checkpoints"} if public_rows else set())
        self.statements: list[str] = []

    def execute(self, sql: Any, params: Sequence[Any] = ()) -> _Cursor:
        text = sql if isinstance(sql, str) else sql.as_string(None)
        text = " ".join(text.split())
        self.statements.append(text)
        if text.startswith("CREATE SCHEMA"):
            self.schemas.add(text.split('"')[1])
        elif "FROM pg_namespace" in text:
            return _Cursor({"found": 1} if params[0] in self.schemas else None)
        elif "FROM pg_catalog.pg_class" in text:
            return _Cursor(
                rows=[
                    {"table_name": name, "readable": self.public_usage and name not in self.unselectable}
                    for name in params[0]
                    if f"public.{name}" in self.tables
                ]
            )
        elif "to_regclass" in text:
            if not self.public_usage and params[0].startswith("public."):
                raise PermissionError("permission denied for schema public")
            return _Cursor({"missing": params[0].replace('"', "") not in self.tables})
        elif text.startswith("SELECT 1 FROM public."):
            table = text.split("public.")[1].split()[0]
            if not self.public_usage or table in self.unselectable:
                raise PermissionError("permission denied")
            return _Cursor({"found": 1} if table in self.rows_in else None)
        return _Cursor()

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        pass

    def position(self, start: str) -> int:
        return next(i for i, text in enumerate(self.statements) if text.startswith(start))


def _provider(database: _Database, schema: str = "tenant_a") -> PostgreSQLConnectionProvider:
    return PostgreSQLConnectionProvider(
        PostgreSQLIntegrationConfig(dsn="postgresql://localhost/test", tenant_schema=schema),
        connection_factory=lambda: database,
    )


def test_task_store_creates_its_missing_schema_after_its_lock_and_before_tables() -> None:
    database = _Database()

    PostgreSQLTaskCheckpointStore(provider=_provider(database))

    lock = database.position("SELECT pg_advisory_xact_lock")
    create_schema = database.position('CREATE SCHEMA IF NOT EXISTS "tenant_a"')
    assert lock < create_schema < database.position("CREATE TABLE")


def test_decision_store_opener_creates_the_missing_schema_before_the_table() -> None:
    database = _Database()

    open_postgresql_decision_checkpoint_store(
        provider=_provider(database),
        payload_codecs=DecisionArtifactPayloadCodecRegistry({}),
    )

    create_schema = database.position('CREATE SCHEMA IF NOT EXISTS "tenant_a"')
    assert create_schema < database.position("CREATE TABLE IF NOT EXISTS decision_checkpoints")


_TABLES = ("task_checkpoints", "task_execution_terminal", "scheduled_resumes", "scheduler_ledger")
_PUBLIC_TABLES = [f"public.{table}" for table in _TABLES]
_TENANT_TABLES = [f"tenant_a.{table}" for table in _TABLES]


def _writes(database: _Database) -> list[str]:
    return [text for text in database.statements if text.startswith(("CREATE", "DELETE", "UPDATE", "INSERT", "ALTER"))]


@pytest.mark.parametrize("own_tables_exist", [False, True])
@pytest.mark.parametrize("table", _TABLES)
def test_rows_left_in_public_refuse_every_open(table: str, own_tables_exist: bool) -> None:
    database = _Database(
        schemas=["tenant_a"] if own_tables_exist else [],
        tables=[f"public.{table}", *(_TENANT_TABLES if own_tables_exist else [])],
        rows_in=[table],
    )

    for _ in range(2):
        with pytest.raises(PostgreSQLUnreadPublicRowsError) as refused:
            PostgreSQLTaskCheckpointStore(provider=_provider(database))

        assert refused.value.tables == (f"public.{table}",)
        assert "tenant_a" in str(refused.value)
        assert f"public.{table}" in str(refused.value)
        assert "postgresql://" not in str(refused.value)
    assert _writes(database) == []


def test_the_refusal_names_every_affected_table() -> None:
    database = _Database(tables=_PUBLIC_TABLES, rows_in=_TABLES)

    with pytest.raises(PostgreSQLUnreadPublicRowsError) as refused:
        open_postgresql_task_checkpoint_store(provider=_provider(database))

    assert refused.value.tables == tuple(_PUBLIC_TABLES)
    assert all(table in str(refused.value) for table in _PUBLIC_TABLES)


@pytest.mark.parametrize("schema_exists", [False, True])
def test_acknowledged_public_rows_are_named_in_one_warning(schema_exists: bool, caplog) -> None:
    database = _Database(
        schemas=["tenant_a"] if schema_exists else [],
        tables=_PUBLIC_TABLES,
        rows_in=["task_execution_terminal", "scheduler_ledger"],
    )

    with caplog.at_level(logging.WARNING):
        open_postgresql_task_checkpoint_store(
            provider=_provider(database),
            acknowledge_unread_public_rows=True,
        )

    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "tenant_a" in message
    assert "public.task_execution_terminal, public.scheduler_ledger" in message
    assert "not read" in message
    assert "postgresql://" not in message
    assert not any(text.startswith(("DELETE", "UPDATE", "INSERT")) for text in database.statements)


@pytest.mark.parametrize(
    ("tables", "rows_in"),
    [([], ()), (_PUBLIC_TABLES, ()), (_TENANT_TABLES, ())],
    ids=["no-tables", "empty-public-tables", "own-tables-only"],
)
def test_no_refusal_and_no_warning_without_public_rows(tables, rows_in, caplog) -> None:
    database = _Database(tables=tables, rows_in=rows_in)

    with caplog.at_level(logging.WARNING):
        PostgreSQLTaskCheckpointStore(provider=_provider(database))

    assert caplog.records == []


def test_public_schema_asks_nothing_about_schemas(caplog) -> None:
    database = _Database(tables=["public.task_checkpoints"], public_rows=True)

    with caplog.at_level(logging.WARNING):
        PostgreSQLTaskCheckpointStore(provider=_provider(database, "public"))

    assert caplog.records == []
    assert not any(
        word in text for text in database.statements for word in ("CREATE SCHEMA", "pg_namespace", "to_regclass")
    )


def test_without_usage_on_public_the_store_opens_and_names_the_tables(caplog) -> None:
    database = _Database(tables=_PUBLIC_TABLES, rows_in=_TABLES, public_usage=False)

    with caplog.at_level(logging.WARNING):
        PostgreSQLTaskCheckpointStore(provider=_provider(database))

    [record] = caplog.records
    assert ", ".join(_PUBLIC_TABLES) in record.getMessage()
    assert "cannot be read" in record.getMessage()
    assert "can run again" in record.getMessage()
    assert "Grant" in record.getMessage() and "acknowledge_unread_public_rows=True" in record.getMessage()
    assert database.position("CREATE TABLE")


def _open_decision_store(database: _Database, **kwargs: Any) -> None:
    open_postgresql_decision_checkpoint_store(
        provider=_provider(database),
        payload_codecs=DecisionArtifactPayloadCodecRegistry({}),
        **kwargs,
    )


def test_decision_checkpoints_left_in_public_refuse_the_open() -> None:
    database = _Database(tables=["public.decision_checkpoints"], rows_in=["decision_checkpoints"])

    with pytest.raises(PostgreSQLUnreadPublicRowsError) as refused:
        _open_decision_store(database)

    assert refused.value.tables == ("public.decision_checkpoints",)
    assert not any(text.startswith("CREATE TABLE") for text in database.statements)


def test_acknowledged_public_decision_checkpoints_are_warned_and_left(caplog) -> None:
    database = _Database(tables=["public.decision_checkpoints"], rows_in=["decision_checkpoints"])

    with caplog.at_level(logging.WARNING):
        _open_decision_store(database, acknowledge_unread_public_rows=True)

    [record] = caplog.records
    assert "public.decision_checkpoints" in record.getMessage()
    assert "not read" in record.getMessage()
    assert not any(text.startswith(("DELETE", "UPDATE", "INSERT")) for text in database.statements)


def test_unreadable_public_decision_checkpoints_warn_with_risk_and_remedy(caplog) -> None:
    database = _Database(tables=["public.decision_checkpoints"], public_usage=False)

    with caplog.at_level(logging.WARNING):
        _open_decision_store(database)

    [record] = caplog.records
    message = record.getMessage()
    assert "public.decision_checkpoints" in message and "cannot be read" in message
    assert "can be made again" in message
    assert "Grant" in message and "acknowledge_unread_public_rows=True" in message


def test_unreadable_public_tables_are_named_and_readable_rows_still_refuse(caplog) -> None:
    database = _Database(
        tables=_PUBLIC_TABLES,
        rows_in=["task_checkpoints"],
        unselectable=["task_execution_terminal", "scheduler_ledger"],
    )

    with caplog.at_level(logging.WARNING), pytest.raises(PostgreSQLUnreadPublicRowsError) as refused:
        PostgreSQLTaskCheckpointStore(provider=_provider(database))

    assert refused.value.tables == ("public.task_checkpoints",)
    [record] = caplog.records
    assert "public.task_execution_terminal, public.scheduler_ledger" in record.getMessage()
    assert _writes(database) == []
