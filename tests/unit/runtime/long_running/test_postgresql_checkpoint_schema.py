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
)
from intergrax.runtime.persistence.postgresql_opens import (
    open_postgresql_decision_checkpoint_store,
)

pytest.importorskip("psycopg")

pytestmark = pytest.mark.unit


class _Cursor:
    def __init__(self, row: dict[str, Any] | None = None) -> None:
        self._row = row
        self.rowcount = 0

    def fetchone(self) -> dict[str, Any] | None:
        return self._row


class _Database:
    """One connection answering the catalog questions about schemas and checkpoint tables."""

    def __init__(
        self,
        *,
        schemas: Sequence[str] = (),
        tables: Sequence[str] = (),
        public_rows: bool = False,
    ) -> None:
        self.schemas = {"public", *schemas}
        self.tables = set(tables)
        self.public_rows = public_rows
        self.statements: list[str] = []

    def execute(self, sql: Any, params: Sequence[Any] = ()) -> _Cursor:
        text = sql if isinstance(sql, str) else sql.as_string(None)
        text = " ".join(text.split())
        self.statements.append(text)
        if text.startswith("CREATE SCHEMA"):
            self.schemas.add(text.split('"')[1])
        elif "FROM pg_namespace" in text:
            return _Cursor({"found": 1} if params[0] in self.schemas else None)
        elif "has_table_privilege" in text:
            return _Cursor({"readable": True if params[0] in self.tables else None})
        elif "to_regclass" in text:
            return _Cursor({"missing": params[0].replace('"', "") not in self.tables})
        elif text.startswith("SELECT 1 FROM public.task_checkpoints"):
            return _Cursor({"found": 1} if self.public_rows else None)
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


@pytest.mark.parametrize("schema_exists", [False, True])
def test_rows_left_in_public_are_named_in_one_warning(schema_exists: bool, caplog) -> None:
    database = _Database(
        schemas=["tenant_a"] if schema_exists else [],
        tables=["public.task_checkpoints"],
        public_rows=True,
    )

    with caplog.at_level(logging.WARNING):
        PostgreSQLTaskCheckpointStore(provider=_provider(database))

    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "tenant_a" in message
    assert "public.task_checkpoints" in message
    assert "not read" in message
    assert "postgresql://" not in message
    assert not any(text.startswith(("DELETE", "UPDATE", "INSERT")) for text in database.statements)


@pytest.mark.parametrize(
    ("tables", "public_rows"),
    [
        ([], False),
        (["public.task_checkpoints"], False),
        (["public.task_checkpoints", "tenant_a.task_checkpoints"], True),
    ],
)
def test_no_warning_without_rows_newly_out_of_reach(tables, public_rows, caplog) -> None:
    database = _Database(tables=tables, public_rows=public_rows)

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
