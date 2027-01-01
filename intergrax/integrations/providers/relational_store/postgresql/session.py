# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""
PostgreSQL connection/session provider — canonical driver and transaction ownership.

Only this module may import ``psycopg`` for relational-store PostgreSQL integration.
Domain adapters consume ``PostgreSQLConnectionProvider`` via typed session APIs.
"""

from __future__ import annotations

import os
import selectors
import time
import weakref
from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from enum import Enum
from typing import Any

from intergrax.integrations.contracts.base import (
    IntegrationConfigurationError,
    IntegrationError,
)
from intergrax.integrations.providers.relational_store.postgresql.config import (
    PostgreSQLIntegrationConfig,
    validate_schema_identifier,
)
from intergrax.utils import attribute_access

_PSYCOPG_INSTALL_GUIDANCE = (
    "PostgreSQL integration requires psycopg. Install with: uv sync --extra integrations-postgresql"
)

_MAX_IDLE_CONNECTIONS = 4
_MAX_IDLE_SECONDS = 60.0
_DEFAULT_REUSE_CHECK_SECONDS = 10.0
# libpq probes an idle TCP connection, so a wait on a dead peer ends. libpq ignores them on Unix sockets.
_KEEPALIVE_DEFAULTS = {"keepalives_idle": 30, "keepalives_interval": 10, "keepalives_count": 3}
# Connections opened by a parent process: closing one in a forked child would end the parent's session,
# so the child only keeps them referenced.
_INHERITED_CONNECTIONS: list[Any] = []


class PostgreSQLIsolationLevel(str, Enum):  # noqa: UP042
    """Bounded PostgreSQL transaction isolation levels."""

    READ_COMMITTED = "READ COMMITTED"
    REPEATABLE_READ = "REPEATABLE READ"
    SERIALIZABLE = "SERIALIZABLE"


def import_psycopg() -> tuple[Any, Any, Any, Any]:
    """Canonical psycopg import boundary for PostgreSQL platform infrastructure."""
    try:
        import psycopg
        from psycopg import errors, sql
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise IntegrationConfigurationError(_PSYCOPG_INSTALL_GUIDANCE) from exc
    return psycopg, errors, dict_row, sql


def is_postgresql_unique_violation(exc: BaseException) -> bool:
    """Detect PostgreSQL unique-constraint violations without leaking driver types to callers."""
    _, errors, _, _ = import_psycopg()
    return isinstance(exc, errors.UniqueViolation)


def is_postgresql_undefined_table(exc: BaseException) -> bool:
    """Detect missing-relation errors without leaking driver types to callers."""
    _, errors, _, _ = import_psycopg()
    return isinstance(exc, errors.UndefinedTable)


class PostgreSQLExecutionResult:
    """Typed execution result for domain SQL repositories."""

    def __init__(self, cursor: Any) -> None:
        self._cursor = cursor

    def fetchone(self) -> Mapping[str, Any] | None:
        row = self._cursor.fetchone()
        if row is None:
            return None
        return dict(row)

    def fetchall(self) -> Sequence[Mapping[str, Any]]:
        return [dict(row) for row in self._cursor.fetchall()]

    @property
    def rowcount(self) -> int:
        return self._cursor.rowcount


class PostgreSQLBoundedFetchTransactionScope(str, Enum):  # noqa: UP042
    """How bounded fetch may use the connection transaction boundary."""

    ADAPTER_OWNED_READONLY = "adapter_owned_readonly"
    CALLER_OWNED = "caller_owned"


class PostgreSQLBoundedFetchSafetyError(IntegrationError):
    """Bounded fetch rejected: connection state is unsafe or ambiguous."""

    def __init__(self, message: str, *, transaction_status: str = "") -> None:
        super().__init__(message)
        self.transaction_status = transaction_status


def classify_postgresql_bounded_fetch_transaction_scope(
    connection: Any,
) -> PostgreSQLBoundedFetchTransactionScope:
    """
    Classify whether bounded fetch may open its own READ ONLY transaction.

    IDLE → adapter-owned READ ONLY may begin. INTRANS → caller-owned; no BEGIN/commit/rollback.
    INERROR, ACTIVE, UNKNOWN, and closed connections fail closed.
    """
    psycopg, _, _, _ = import_psycopg()
    pq = psycopg.pq

    if attribute_access.optional_bool(connection, "closed"):
        raise PostgreSQLBoundedFetchSafetyError(
            "PostgreSQL connection is closed; bounded fetch cannot proceed.",
            transaction_status="closed",
        )

    status = connection.info.transaction_status
    if status == pq.TransactionStatus.IDLE:
        return PostgreSQLBoundedFetchTransactionScope.ADAPTER_OWNED_READONLY
    if status == pq.TransactionStatus.INTRANS:
        return PostgreSQLBoundedFetchTransactionScope.CALLER_OWNED
    if status == pq.TransactionStatus.INERROR:
        raise PostgreSQLBoundedFetchSafetyError(
            "PostgreSQL connection is in failed transaction state (INERROR); "
            "caller must roll back before bounded fetch.",
            transaction_status="INERROR",
        )
    if status == pq.TransactionStatus.ACTIVE:
        raise PostgreSQLBoundedFetchSafetyError(
            "PostgreSQL connection has an active query; bounded fetch rejected.",
            transaction_status="ACTIVE",
        )
    raise PostgreSQLBoundedFetchSafetyError(
        "PostgreSQL transaction status is UNKNOWN; bounded fetch fails closed.",
        transaction_status="UNKNOWN",
    )


def set_local_config(
    session: PostgreSQLSession,
    setting: str,
    value: str,
) -> None:
    """Apply a transaction-local PostgreSQL configuration value via parameterized set_config."""
    session.execute(
        "SELECT set_config(%s, %s, true)",
        (setting, value),
    )


class PostgreSQLSession:
    """Parameterized SQL session over a single PostgreSQL connection."""

    def __init__(self, connection: Any) -> None:
        self._connection = connection

    def execute(self, sql: str, params: Sequence[Any] = ()) -> PostgreSQLExecutionResult:
        cursor = self._connection.execute(sql, params)
        return PostgreSQLExecutionResult(cursor)

    def execute_statement(self, statement: Any) -> PostgreSQLExecutionResult:
        """Execute a driver-composed SQL statement via the platform session boundary."""
        cursor = self._connection.execute(statement)
        return PostgreSQLExecutionResult(cursor)

    def commit(self) -> None:
        self._connection.commit()

    def rollback(self) -> None:
        self._connection.rollback()


def _close_quietly(connection: Any) -> None:
    with suppress(Exception):
        connection.close()


def _discard(connection: Any, pid: int) -> None:
    if pid == os.getpid():
        _close_quietly(connection)
    else:
        _INHERITED_CONNECTIONS.append(connection)


def _discard_all(idle: deque[tuple[Any, float, int]]) -> None:
    while True:
        try:
            connection, _, pid = idle.pop()
        except IndexError:
            return
        _discard(connection, pid)


def _rolled_back(connection: Any, answer_seconds: Callable[[], float]) -> bool:
    """
    Roll back uncommitted work; True only when the connection is safe to hand out again.

    Waits at most ``answer_seconds()`` for the server. Never raises: the caller already has its outcome.
    """

    def unusable() -> bool:
        return any(attribute_access.optional_bool(connection, name) for name in ("closed", "broken", "autocommit"))

    if unusable():
        return False
    try:
        pgconn = attribute_access.optional(connection, "pgconn", None)
        if pgconn is None:
            connection.rollback()
        else:
            psycopg, _, _, _ = import_psycopg()
            # As the driver does: nothing is sent outside a transaction.
            idle = pgconn.transaction_status == psycopg.pq.TransactionStatus.IDLE
            if not idle and not _command_answered(pgconn, b"ROLLBACK", answer_seconds()):
                return False
    except Exception:
        return False
    return not unusable()


class _IdleConnections:
    """
    Bounded set of idle connections of one provider (one DSN, one schema).

    Borrowing never blocks. ``deque.pop`` is atomic, so two threads never receive the same connection,
    and no lock exists that a fork could leave held.
    """

    def __init__(self) -> None:
        self._idle: deque[tuple[Any, float, int]] = deque()
        self.generation = 0
        weakref.finalize(self, _discard_all, self._idle)

    def take(self) -> Any | None:
        while True:
            try:
                connection, returned_at, pid = self._idle.pop()
            except IndexError:
                return None
            if pid == os.getpid() and time.monotonic() - returned_at < _MAX_IDLE_SECONDS:
                return connection
            _discard(connection, pid)

    def give_back(
        self,
        connection: Any,
        *,
        reusable: bool,
        pid: int,
        generation: int,
        answer_seconds: Callable[[], float],
    ) -> None:
        if (
            pid != os.getpid()
            or not reusable
            or generation != self.generation
            or not _rolled_back(connection, answer_seconds)
        ):
            _discard(connection, pid)
            return
        self._idle.append((connection, time.monotonic(), pid))
        if generation != self.generation:  # closed between the check above and the append
            self.drop_idle()
        self._trim()

    def _trim(self) -> None:
        """Close the oldest idle connections above the size or age bound."""
        while True:
            try:
                oldest = self._idle.popleft()
            except IndexError:
                return
            connection, returned_at, pid = oldest
            if len(self._idle) < _MAX_IDLE_CONNECTIONS and time.monotonic() - returned_at < _MAX_IDLE_SECONDS:
                self._idle.appendleft(oldest)
                return
            _discard(connection, pid)

    def drop_idle(self) -> None:
        _discard_all(self._idle)

    def close(self) -> None:
        """Close idle connections; those borrowed now are closed when they come back."""
        self.generation += 1
        self.drop_idle()


def _session_reset_answered(pgconn: Any, timeout: float) -> bool:
    """
    Run ``DISCARD ALL`` on an idle connection within ``timeout`` seconds.

    Proves the server still answers and clears session state left by the previous borrower.
    """
    return _command_answered(pgconn, b"DISCARD ALL", timeout)


def _command_answered(pgconn: Any, command: bytes, timeout: float) -> bool:
    """
    True when ``command`` succeeds within ``timeout`` seconds.

    The driver's blocking calls have no time limit, so the libpq calls are driven here.
    """
    psycopg, _, _, _ = import_psycopg()
    deadline = time.monotonic() + timeout
    with selectors.DefaultSelector() as selector:
        selector.register(pgconn.socket, selectors.EVENT_READ | selectors.EVENT_WRITE)
        pgconn.send_query(command)
        while pgconn.flush():
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                return False
            pgconn.consume_input()
        selector.modify(pgconn.socket, selectors.EVENT_READ)
        succeeded = False
        while True:
            pgconn.consume_input()
            while not pgconn.is_busy():
                result = pgconn.get_result()
                if result is None:
                    return succeeded
                succeeded = result.status == psycopg.pq.ExecStatus.COMMAND_OK
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                return False


class PostgreSQLConnectionProvider:
    """
    Platform-owned PostgreSQL connection lifecycle for transactional domain repositories.

    Owns driver loading, connection acquisition, search_path setup, schema identifier safety,
    and explicit transaction boundaries.

    Each use opens and closes its own connection unless ``reuse_idle_connections`` is set.
    """

    def __init__(
        self,
        config: PostgreSQLIntegrationConfig,
        *,
        connection_factory: Callable[[], Any] | None = None,
        tenant_schema: str | None = None,
        reuse_idle_connections: bool = False,
    ) -> None:
        self._config = config
        self._connection_factory = connection_factory
        resolved_schema = tenant_schema or config.tenant_schema or "public"
        self._tenant_schema = validate_schema_identifier(resolved_schema)
        self._idle = _IdleConnections() if reuse_idle_connections else None

    @property
    def config(self) -> PostgreSQLIntegrationConfig:
        return self._config

    @property
    def tenant_schema(self) -> str:
        return self._tenant_schema

    def open_configured_connection(self) -> Any:
        """Open a connection with search_path applied and committed. Caller owns lifecycle."""
        connection = self._open_raw_connection()
        self._apply_search_path_on_connection(connection)
        connection.commit()
        return connection

    @contextmanager
    def connection(self) -> Generator[PostgreSQLSession, None, None]:
        pool = self._idle
        if pool is None:
            connection = self._open_raw_connection()
            session = PostgreSQLSession(connection)
            try:
                self._apply_search_path_on_connection(connection)
                yield session
            finally:
                connection.close()
            return
        generation = pool.generation  # before the borrow: a close during it must reach this connection
        connection = self._borrow(pool)
        pid = os.getpid()
        completed = False
        try:
            yield PostgreSQLSession(connection)
            completed = True
        finally:
            pool.give_back(
                connection,
                reusable=completed,
                pid=pid,
                generation=generation,
                answer_seconds=self._reuse_check_seconds,
            )

    def close_idle_connections(self) -> None:
        """Close reused connections; the provider stays usable."""
        if self._idle is not None:
            self._idle.close()

    def _borrow(self, pool: _IdleConnections) -> Any:
        """
        Return a connection with search_path applied, before any statement of the caller.

        A dead idle connection is replaced here. Nothing of the caller is ever sent twice.
        """
        idle = pool.take()
        if idle is not None:
            try:
                if self._answers(idle):
                    self._apply_search_path_on_connection(idle)
                    return idle
            except Exception:
                pass  # dead connection: replaced below
            except BaseException:
                _close_quietly(idle)
                raise
            _close_quietly(idle)
            # The others share its fate after a restart or an outage; checking each would add up the waits.
            pool.drop_idle()
        connection = self._open_raw_connection()
        try:
            # Server-side prepared statements would not survive the reset between borrowers.
            connection.prepare_threshold = None
            self._apply_search_path_on_connection(connection)
        except BaseException:
            _close_quietly(connection)
            raise
        return connection

    def _answers(self, connection: Any) -> bool:
        pgconn = attribute_access.optional(connection, "pgconn", None)
        if pgconn is None:  # injected connection without libpq: the search_path statement is the check
            return True
        return _session_reset_answered(pgconn, self._reuse_check_seconds())

    def _reuse_check_seconds(self) -> float:
        """The DSN's connect_timeout (libpq minimum 2 s) or a default below the driver's 130 s."""
        psycopg, _, _, _ = import_psycopg()
        options = psycopg.conninfo.conninfo_to_dict(self._config.connection_string())
        value = options.get("connect_timeout") or os.environ.get("PGCONNECT_TIMEOUT")
        seconds = int(value) if value else 0
        return float(max(2, seconds)) if seconds > 0 else _DEFAULT_REUSE_CHECK_SECONDS

    @contextmanager
    def transaction(
        self,
        *,
        isolation_level: PostgreSQLIsolationLevel = PostgreSQLIsolationLevel.READ_COMMITTED,
    ) -> Generator[PostgreSQLSession, None, None]:
        with self.connection() as session:
            session.execute(f"SET TRANSACTION ISOLATION LEVEL {isolation_level.value}")
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    def ensure_schema_exists(self, session: PostgreSQLSession, schema_name: str | None = None) -> None:
        schema = validate_schema_identifier(schema_name or self._tenant_schema)
        if schema == "public":
            return
        # CREATE SCHEMA checks the database privilege even with IF NOT EXISTS, so ask first. The lock
        # keeps concurrent creators, which IF NOT EXISTS does not serialize, apart until commit.
        if self._schema_present(session, schema):
            return
        session.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"schema:{schema}",))
        if self._schema_present(session, schema):
            return
        _, _, _, sql = import_psycopg()
        statement = sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema))
        session.execute_statement(statement)

    @staticmethod
    def _schema_present(session: PostgreSQLSession, schema: str) -> bool:
        statement = "SELECT 1 AS found FROM pg_namespace WHERE nspname = %s"
        return session.execute(statement, (schema,)).fetchone() is not None

    def _open_raw_connection(self) -> Any:
        if self._connection_factory is not None:
            return self._connection_factory()
        psycopg, _, dict_row, _ = import_psycopg()
        return psycopg.connect(
            self._config.connection_string(),
            row_factory=dict_row,
            **self._connect_defaults(psycopg),
        )

    def _connect_defaults(self, psycopg: Any) -> dict[str, Any]:
        """
        Connection parameters added to the DSN: keepalives it does not set, and the statement timeout.

        A service definition may set keepalives itself and would lose to these, so it gets none.
        The timeout is a startup option: it is the session default, which ``DISCARD ALL`` restores.
        """
        present = dict(psycopg.conninfo.conninfo_to_dict(self._config.connection_string()))
        added: dict[str, Any] = {}
        if "service" not in present and not os.environ.get("PGSERVICE"):
            added = {name: value for name, value in _KEEPALIVE_DEFAULTS.items() if name not in present}
        timeout = self._config.statement_timeout_seconds
        if timeout is not None:
            options = present.get("options") or os.environ.get("PGOPTIONS", "")
            added["options"] = f"{options} -c statement_timeout={max(1, round(timeout * 1000))}".strip()
        return added

    def _apply_search_path_on_connection(self, connection: Any) -> None:
        schema = validate_schema_identifier(self._tenant_schema)
        _, _, _, sql = import_psycopg()
        statement = sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema))
        connection.execute(statement)
