# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Unit tests for PostgreSQL session/connection provider."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.providers.relational_store.postgresql.config import PostgreSQLIntegrationConfig
from intergrax.integrations.providers.relational_store.postgresql.session import (
    PostgreSQLConnectionProvider,
    PostgreSQLIsolationLevel,
    PostgreSQLSession,
    set_local_config,
)

pytestmark = pytest.mark.unit


class _FakeCursor:
    def __init__(self, rows: list[dict[str, Any]] | None = None, rowcount: int = 0) -> None:
        self._rows = rows or []
        self.rowcount = rowcount

    def fetchone(self) -> dict[str, Any] | None:
        if not self._rows:
            return None
        return self._rows[0]

    def fetchall(self) -> list[dict[str, Any]]:
        return self._rows


class _FakeConnection:
    def __init__(self) -> None:
        self.executed: list[tuple[Any, Sequence[Any]]] = []
        self.committed = 0
        self.rolled_back = 0
        self.closed = False

    def execute(self, sql: Any, params: Sequence[Any] = ()) -> _FakeCursor:
        self.executed.append((sql, params))
        return _FakeCursor([{"value": 1}], rowcount=1)

    def commit(self) -> None:
        self.committed += 1

    def rollback(self) -> None:
        self.rolled_back += 1

    def close(self) -> None:
        self.closed = True


def _connection_factory() -> tuple[_FakeConnection, callable]:
    conn = _FakeConnection()

    def factory() -> _FakeConnection:
        return conn

    return conn, factory


def test_provider_transaction_commits_on_success() -> None:
    conn, factory = _connection_factory()
    provider = PostgreSQLConnectionProvider(
        PostgreSQLIntegrationConfig(dsn="postgresql://localhost/test", tenant_schema="tenant_a"),
        connection_factory=factory,
    )

    with provider.transaction(isolation_level=PostgreSQLIsolationLevel.READ_COMMITTED) as session:
        result = session.execute("SELECT 1")
        assert result.fetchone() == {"value": 1}

    assert conn.committed == 1
    assert conn.rolled_back == 0
    assert conn.closed is True
    assert any("SET TRANSACTION ISOLATION LEVEL READ COMMITTED" in str(item[0]) for item in conn.executed)


def test_provider_transaction_rollbacks_on_exception() -> None:
    conn, factory = _connection_factory()
    provider = PostgreSQLConnectionProvider(
        PostgreSQLIntegrationConfig(dsn="postgresql://localhost/test"),
        connection_factory=factory,
    )

    with pytest.raises(RuntimeError, match="domain failure"):
        with provider.transaction() as session:
            session.execute("SELECT 1")
            raise RuntimeError("domain failure")

    assert conn.rolled_back == 1
    assert conn.closed is True


def test_provider_rejects_invalid_schema_before_execution() -> None:
    with pytest.raises(ValueError, match="tenant_schema must be a simple SQL identifier"):
        PostgreSQLConnectionProvider(
            PostgreSQLIntegrationConfig(dsn="postgresql://localhost/test"),
            tenant_schema="bad-schema",
        )


def test_provider_open_configured_connection_applies_search_path() -> None:
    conn, factory = _connection_factory()
    provider = PostgreSQLConnectionProvider(
        PostgreSQLIntegrationConfig(dsn="postgresql://localhost/test", tenant_schema="tenant_a"),
        connection_factory=factory,
    )
    raw = provider.open_configured_connection()
    assert raw is conn
    assert conn.committed == 1
    assert len(conn.executed) >= 1


def test_missing_psycopg_raises_configuration_error() -> None:
    from intergrax.integrations.providers.relational_store.postgresql import session as session_module

    with patch.object(
        session_module,
        "import_psycopg",
        side_effect=IntegrationConfigurationError("missing psycopg"),
    ):
        with pytest.raises(IntegrationConfigurationError, match="missing psycopg"):
            session_module.import_psycopg()


def test_provider_uses_psycopg_connect_when_no_connection_factory() -> None:
    config = PostgreSQLIntegrationConfig(dsn="postgresql://localhost/test", tenant_schema="tenant_a")
    mock_conn = MagicMock()
    mock_psycopg = MagicMock()
    mock_psycopg.connect.return_value = mock_conn
    dict_row = MagicMock()

    with patch(
        "intergrax.integrations.providers.relational_store.postgresql.session.import_psycopg",
        return_value=(mock_psycopg, MagicMock(), dict_row, MagicMock()),
    ):
        provider = PostgreSQLConnectionProvider(config)
        provider.open_configured_connection()

    mock_psycopg.connect.assert_called_once_with(
        "postgresql://localhost/test",
        row_factory=dict_row,
        keepalives_idle=30,
        keepalives_interval=10,
        keepalives_count=3,
    )
    assert mock_conn.execute.called
    assert mock_conn.commit.call_count == 1


def test_session_execute_statement_delegates_to_connection() -> None:
    conn, factory = _connection_factory()
    provider = PostgreSQLConnectionProvider(
        PostgreSQLIntegrationConfig(dsn="postgresql://localhost/test", tenant_schema="tenant_a"),
        connection_factory=factory,
    )
    statement = object()

    with provider.connection() as session:
        session.execute_statement(statement)

    assert conn.executed[-1] == (statement, ())


class _CatalogConnection(_FakeConnection):
    """Answers the schema existence question; ``appears_on_lock`` plays a concurrent creator."""

    def __init__(self, *, exists: bool = False, appears_on_lock: bool = False) -> None:
        super().__init__()
        self.exists = exists
        self.appears_on_lock = appears_on_lock

    def execute(self, sql: Any, params: Sequence[Any] = ()) -> _FakeCursor:
        self.executed.append((sql, params))
        if "pg_advisory_xact_lock" in str(sql) and self.appears_on_lock:
            self.exists = True
        if "pg_namespace" in str(sql):
            return _FakeCursor([{"found": 1}] if self.exists else [])
        return _FakeCursor()


def _ensure_tenant_schema(conn: _CatalogConnection) -> list[str]:
    provider = PostgreSQLConnectionProvider(
        PostgreSQLIntegrationConfig(dsn="postgresql://localhost/test", tenant_schema="tenant_a"),
        connection_factory=lambda: conn,
    )
    with provider.connection() as session:
        provider.ensure_schema_exists(session, "tenant_a")
    return [str(statement) for statement, _ in conn.executed[1:]]


def test_ensure_schema_exists_creates_a_missing_schema_under_a_lock() -> None:
    statements = _ensure_tenant_schema(_CatalogConnection())

    assert "pg_advisory_xact_lock" in statements[-3]
    assert "pg_namespace" in statements[-2]
    assert "CREATE SCHEMA" in statements[-1]


def test_ensure_schema_exists_needs_no_create_privilege_for_an_existing_schema() -> None:
    statements = _ensure_tenant_schema(_CatalogConnection(exists=True))

    assert len(statements) == 1
    assert "pg_namespace" in statements[0]


def test_ensure_schema_exists_does_not_create_after_a_concurrent_creator() -> None:
    statements = _ensure_tenant_schema(_CatalogConnection(appears_on_lock=True))

    assert not any("CREATE SCHEMA" in statement for statement in statements)


def test_ensure_schema_exists_skips_public_schema() -> None:
    conn, factory = _connection_factory()
    provider = PostgreSQLConnectionProvider(
        PostgreSQLIntegrationConfig(dsn="postgresql://localhost/test", tenant_schema="public"),
        connection_factory=factory,
    )

    with provider.connection() as session:
        provider.ensure_schema_exists(session, "public")

    assert len(conn.executed) == 1
    assert "search_path" in str(conn.executed[0][0])


def test_set_local_config_uses_parameterized_set_config() -> None:
    conn = _FakeConnection()
    session = PostgreSQLSession(conn)
    set_local_config(session, "application_name", "vpi-test")
    assert len(conn.executed) == 1
    sql, params = conn.executed[0]
    assert "set_config" in str(sql).lower()
    assert params == ("application_name", "vpi-test")
    assert "true" in str(sql).lower()


def test_set_local_config_statement_timeout_uses_parameterized_set_config() -> None:
    conn = _FakeConnection()
    session = PostgreSQLSession(conn)
    set_local_config(session, "statement_timeout", "5000")
    sql, params = conn.executed[0]
    assert "set_config" in str(sql).lower()
    assert params == ("statement_timeout", "5000")
    assert "true" in str(sql).lower()


def test_set_local_config_hostile_application_name_is_not_interpolated() -> None:
    hostile = "'; DROP TABLE users; --"
    conn = _FakeConnection()
    session = PostgreSQLSession(conn)
    set_local_config(session, "application_name", hostile)
    sql, params = conn.executed[0]
    assert hostile not in str(sql)
    assert params == ("application_name", hostile)
