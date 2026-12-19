# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""PostgreSQL relational store adapter — ``RelationalStore`` facade (no driver I/O here)."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.relational_store_bounded_query import (
    RelationalStoreBoundedQueryPort,
)
from intergrax.integrations.providers.relational_store.postgresql.config import PostgreSQLIntegrationConfig
from intergrax.integrations.providers.relational_store.postgresql.session import (
    PostgreSQLBoundedFetchTransactionScope,
    classify_postgresql_bounded_fetch_transaction_scope,
)
from intergrax.integrations.relational_bounded_row_accumulation import (
    accumulate_bounded_sql_rows,
)

_CANCEL_TIMEOUT_SECONDS = 5.0


def _query_canceled_error() -> BaseException:
    from psycopg import errors

    return errors.QueryCanceled("bounded fetch canceled by cancel_backend()")


def _close_quietly(connection: Any) -> None:
    try:
        connection.close()
    except BaseException:
        pass


class _FetchCancelToken:
    """Cancel flag of one bounded fetch; set only under the store's cancel lock."""

    __slots__ = ("requested",)

    def __init__(self) -> None:
        self.requested = False


class _PostgreSQLRelationalStore(RelationalStoreBoundedQueryPort):
    """
    Minimal ``RelationalStore`` over an existing PostgreSQL connection.

    Connections are opened only in ``opens.open_postgresql_relational_store()``.
    Tier-3 code MUST use ``create_postgresql_relational_store()`` or ``profile.resolve()``.
    """

    def __init__(
        self,
        config: PostgreSQLIntegrationConfig,
        connection: Any,
    ) -> None:
        self._config = config
        self._connection = connection
        # Cancellation state: guarded by ``_cancel_lock``. Every bounded fetch in progress
        # owns one token; a cancel marks the tokens active at that moment, so one fetch
        # starting or ending never clears the pending cancel of another.
        self._cancel_lock = threading.Lock()
        self._active_fetches: set[_FetchCancelToken] = set()
        self._cancel_timeout_seconds = _CANCEL_TIMEOUT_SECONDS

    @property
    def config(self) -> PostgreSQLIntegrationConfig:
        return self._config

    def connect(self) -> None:
        """Connection is established by ``opens`` before this adapter is constructed."""
        if self._connection is None:
            raise IntegrationConfigurationError(
                "PostgreSQL store is closed; create a new store via create_postgresql_relational_store()"
            )

    def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        conn = self._require_connection()
        try:
            conn.execute(sql, params)
            conn.commit()
        except BaseException:
            try:
                conn.rollback()
            except BaseException:  # noqa: BLE001 - a failing rollback must not hide the original error
                pass
            raise

    def fetch_all(self, sql: str, params: Sequence[Any] = ()) -> Sequence[Mapping[str, Any]]:
        conn = self._require_connection()
        cursor = conn.execute(sql, params)
        rows = cursor.fetchall()
        return [dict(row) for row in rows]

    def fetch_query_bounded(
        self,
        sql: str,
        params: Sequence[Any] = (),
        *,
        max_rows: int,
        max_result_bytes: int,
    ) -> tuple[tuple[Mapping[str, Any], ...], bool, str]:
        """
        Fetch with row/byte ceilings using a PostgreSQL server-side cursor.

        On an idle connection, opens a dedicated READ ONLY transaction and commits it
        after the cursor is closed. Inside a caller-owned transaction, uses a named
        server-side cursor only — no commit or rollback of caller state.
        """
        conn = self._require_connection()
        scope = classify_postgresql_bounded_fetch_transaction_scope(conn)
        owns_readonly_transaction = scope == PostgreSQLBoundedFetchTransactionScope.ADAPTER_OWNED_READONLY
        cursor_name = f"igx_bq_{uuid.uuid4().hex}"
        token = self._begin_bounded_fetch()
        cursor: Any | None = None
        fetch_error: BaseException | None = None
        result: tuple[tuple[Mapping[str, Any], ...], bool, str] | None = None
        try:
            if owns_readonly_transaction:
                conn.execute("BEGIN READ ONLY")
            cursor = conn.cursor(cursor_name)
            cursor.itersize = 1
            cursor.execute(sql, params)

            def _row_iter():
                for row in cursor:
                    self._raise_if_cancel_requested(token)
                    yield dict(row)

            accumulated, truncated, reason = accumulate_bounded_sql_rows(
                _row_iter(),
                max_rows=max_rows,
                max_result_bytes=max_result_bytes,
            )
            result = (tuple(accumulated), truncated, reason)
        except BaseException as exc:
            fetch_error = exc
        finally:
            if cursor is not None:
                try:
                    cursor.close()
                except BaseException as close_exc:
                    if fetch_error is None:
                        fetch_error = close_exc
            # A cancel requested before this point wins, even after the last row.
            # Ending the fetch under the lock means a later cancel cannot target it.
            if self._end_bounded_fetch(token) and fetch_error is None:
                fetch_error = _query_canceled_error()

        if fetch_error is not None:
            if owns_readonly_transaction:
                try:
                    conn.rollback()
                except Exception:
                    pass
            raise fetch_error

        if owns_readonly_transaction:
            try:
                conn.commit()
            except BaseException:
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise
        assert result is not None
        return result

    def cancel_backend(self) -> None:
        """
        Request cancellation of work on the store connection (physical cancel).

        Always asks the server to cancel a running statement. Every bounded fetch in
        progress at this moment is also flagged, so each ends with ``QueryCanceled`` even
        when the request lands between two FETCH statements (PostgreSQL ignores a cancel
        that arrives while no statement runs). With no fetch in progress nothing is
        flagged, and a fetch started later is not affected.

        The cancel is sent while the cancel lock is held, so no bounded fetch can end
        (and move on to COMMIT or the next statement) between the flag and the cancel.
        The wait is bounded: when the driver does not return within the timeout,
        ``TimeoutError`` is raised, the lock is released and the connection is discarded:
        the late driver cancel could otherwise land on a later statement of the same
        connection. The store is then closed (``_require_connection`` raises); the
        flagged fetches still end with ``QueryCanceled`` and never commit.
        """
        conn = self._require_connection()
        failure: list[BaseException] = []

        def _send_cancel() -> None:
            try:
                conn.cancel()
            except BaseException as exc:
                failure.append(exc)

        with self._cancel_lock:
            for token in self._active_fetches:
                token.requested = True
            sender = threading.Thread(target=_send_cancel, name="igx-pg-cancel", daemon=True)
            sender.start()
            sender.join(self._cancel_timeout_seconds)
            if sender.is_alive():
                # The driver cancel may still finish late and would then hit whatever statement runs on
                # this connection next. Discard the connection now (under the cancel lock), so no later
                # statement can be issued on it; closing it is best effort and never blocks the caller.
                self._connection = None
                threading.Thread(
                    target=_close_quietly,
                    args=(conn,),
                    name="igx-pg-discard",
                    daemon=True,
                ).start()
                raise TimeoutError(
                    "PostgreSQL cancel_backend() did not complete in time; the connection was discarded "
                    "and the store must be re-created"
                )
        if failure:
            raise failure[0]

    def _begin_bounded_fetch(self) -> _FetchCancelToken:
        token = _FetchCancelToken()
        with self._cancel_lock:
            self._active_fetches.add(token)
        return token

    def _end_bounded_fetch(self, token: _FetchCancelToken) -> bool:
        """Mark this fetch finished; return True if a cancel was requested during it."""
        with self._cancel_lock:
            self._active_fetches.discard(token)
            return token.requested

    @staticmethod
    def _raise_if_cancel_requested(token: _FetchCancelToken) -> None:
        if token.requested:
            raise _query_canceled_error()

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def release_connection_for_collaborative_work_materialization(
        self,
    ) -> tuple[PostgreSQLIntegrationConfig, Callable[[], Any]]:
        """Transfer sole connection ownership to Collaborative Work materialization."""
        connection = self._require_connection()
        self._connection = None
        config = self._config

        def _reuse_connection() -> Any:
            return connection

        return config, _reuse_connection

    def _require_connection(self) -> Any:
        if self._connection is None:
            raise IntegrationConfigurationError(
                "PostgreSQL store is closed; create a new store via create_postgresql_relational_store()"
            )
        return self._connection
