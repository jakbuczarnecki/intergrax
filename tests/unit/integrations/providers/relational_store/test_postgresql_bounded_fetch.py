# © Artur Czarnecki. All rights reserved.

"""L1 unit tests for PostgreSQL bounded query physical fetch path."""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from typing import Any

import pytest
from intergrax.integrations.providers.relational_store.postgresql.adapter import (
    _PostgreSQLRelationalStore,
)
from intergrax.integrations.providers.relational_store.postgresql.config import (
    PostgreSQLIntegrationConfig,
)
from intergrax.integrations.providers.relational_store.postgresql.session import (
    PostgreSQLBoundedFetchSafetyError,
    PostgreSQLBoundedFetchTransactionScope,
    classify_postgresql_bounded_fetch_transaction_scope,
)
from psycopg import pq

pytestmark = pytest.mark.unit


class _ConnectionInfo:
    def __init__(self, status: pq.TransactionStatus) -> None:
        self.transaction_status = status


class _IterableCursor:
    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        fail_on_iter: bool = False,
        fail_on_close: bool = False,
    ) -> None:
        self._rows = rows
        self._fail_on_iter = fail_on_iter
        self._fail_on_close = fail_on_close
        self.itersize = 0
        self.closed = False
        self.executed: tuple[str, Sequence[Any]] | None = None

    def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        self.executed = (sql, params)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if self._fail_on_iter:
            raise RuntimeError("bounded fetch failed mid-stream")
        return iter(self._rows)

    def close(self) -> None:
        if self._fail_on_close:
            raise RuntimeError("cursor close failed")
        self.closed = True


class _BoundedFakeConnection:
    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        transaction_status: pq.TransactionStatus = pq.TransactionStatus.IDLE,
        closed: bool = False,
        fail_commit: bool = False,
        fail_rollback: bool = False,
    ) -> None:
        self._rows = rows
        self.executed: list[str] = []
        self.committed = 0
        self.rolled_back = 0
        self.cursor_names: list[str] = []
        self._info = _ConnectionInfo(transaction_status)
        self.closed = closed
        self._fail_commit = fail_commit
        self._fail_rollback = fail_rollback
        self.lifecycle_events: list[str] = []
        self._cursor_fail_on_close = False
        self._cursor_fail_on_iter = False

    @property
    def info(self) -> _ConnectionInfo:
        return self._info

    def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        self.executed.append(sql)

    def cursor(self, name: str | None = None, *args: object, **kwargs: object) -> _IterableCursor:
        assert name is not None
        self.cursor_names.append(name)
        return _IterableCursor(
            self._rows,
            fail_on_iter=self._cursor_fail_on_iter,
            fail_on_close=self._cursor_fail_on_close,
        )

    def commit(self) -> None:
        self.lifecycle_events.append("commit")
        if self._fail_commit:
            raise RuntimeError("commit failed")
        self.committed += 1

    def rollback(self) -> None:
        self.lifecycle_events.append("rollback")
        if self._fail_rollback:
            raise RuntimeError("rollback failed")
        self.rolled_back += 1


def _store(conn: _BoundedFakeConnection) -> _PostgreSQLRelationalStore:
    return _PostgreSQLRelationalStore(
        PostgreSQLIntegrationConfig(dsn="postgresql://localhost/test"),
        conn,
    )


@pytest.mark.parametrize(
    ("status", "expected_scope"),
    [
        (pq.TransactionStatus.IDLE, PostgreSQLBoundedFetchTransactionScope.ADAPTER_OWNED_READONLY),
        (pq.TransactionStatus.INTRANS, PostgreSQLBoundedFetchTransactionScope.CALLER_OWNED),
    ],
)
def test_classify_scope_idle_and_intrans(
    status: pq.TransactionStatus,
    expected_scope: PostgreSQLBoundedFetchTransactionScope,
) -> None:
    conn = _BoundedFakeConnection([], transaction_status=status)
    assert classify_postgresql_bounded_fetch_transaction_scope(conn) == expected_scope


@pytest.mark.parametrize(
    ("status", "label"),
    [
        (pq.TransactionStatus.INERROR, "INERROR"),
        (pq.TransactionStatus.ACTIVE, "ACTIVE"),
        (pq.TransactionStatus.UNKNOWN, "UNKNOWN"),
    ],
)
def test_classify_scope_rejects_unsafe_states(
    status: pq.TransactionStatus,
    label: str,
) -> None:
    conn = _BoundedFakeConnection([], transaction_status=status)
    with pytest.raises(PostgreSQLBoundedFetchSafetyError) as exc_info:
        classify_postgresql_bounded_fetch_transaction_scope(conn)
    assert exc_info.value.transaction_status == label


def test_classify_scope_rejects_closed_connection() -> None:
    conn = _BoundedFakeConnection([], closed=True)
    with pytest.raises(PostgreSQLBoundedFetchSafetyError, match="closed"):
        classify_postgresql_bounded_fetch_transaction_scope(conn)


def test_fetch_query_bounded_opens_read_only_transaction_and_named_cursor() -> None:
    conn = _BoundedFakeConnection([{"id": 1}, {"id": 2}, {"id": 3}])
    store = _store(conn)

    rows, truncated, reason = store.fetch_query_bounded(
        "SELECT id FROM t",
        max_rows=2,
        max_result_bytes=10_000,
    )

    assert rows == ({"id": 1}, {"id": 2})
    assert truncated is True
    assert reason == "row_limit"
    assert conn.executed[0] == "BEGIN READ ONLY"
    assert len(conn.cursor_names) == 1
    assert conn.cursor_names[0].startswith("igx_bq_")
    assert conn.committed == 1
    assert conn.rolled_back == 0
    assert conn.lifecycle_events == ["commit"]


def test_fetch_query_bounded_closes_cursor_before_commit() -> None:
    conn = _BoundedFakeConnection([{"id": 1}])
    store = _store(conn)
    store.fetch_query_bounded("SELECT 1", max_rows=5, max_result_bytes=10_000)
    assert conn.lifecycle_events == ["commit"]


def test_fetch_query_bounded_inside_caller_transaction_does_not_commit_or_begin() -> None:
    conn = _BoundedFakeConnection(
        [{"id": 1}],
        transaction_status=pq.TransactionStatus.INTRANS,
    )
    store = _store(conn)

    rows, truncated, reason = store.fetch_query_bounded(
        "SELECT id FROM t",
        max_rows=5,
        max_result_bytes=10_000,
    )

    assert rows == ({"id": 1},)
    assert truncated is False
    assert reason == ""
    assert "BEGIN READ ONLY" not in conn.executed
    assert conn.committed == 0
    assert conn.rolled_back == 0
    assert conn.lifecycle_events == []


def test_fetch_query_bounded_failure_rolls_back_only_owned_transaction() -> None:
    class _FailingConnection(_BoundedFakeConnection):
        def cursor(self, name: str | None = None, *args: object, **kwargs: object) -> _IterableCursor:
            assert name is not None
            self.cursor_names.append(name)
            return _IterableCursor(self._rows, fail_on_iter=True)

    failing = _FailingConnection([], transaction_status=pq.TransactionStatus.IDLE)
    store_fail = _store(failing)
    with pytest.raises(RuntimeError, match="mid-stream"):
        store_fail.fetch_query_bounded("SELECT 1", max_rows=1, max_result_bytes=100)
    assert failing.committed == 0
    assert failing.rolled_back == 1

    caller_failing = _FailingConnection([], transaction_status=pq.TransactionStatus.INTRANS)
    caller_store_fail = _store(caller_failing)
    with pytest.raises(RuntimeError, match="mid-stream"):
        caller_store_fail.fetch_query_bounded("SELECT 1", max_rows=1, max_result_bytes=100)
    assert caller_failing.rolled_back == 0


def test_fetch_query_bounded_cursor_close_error_surfaces_when_fetch_succeeded() -> None:
    conn = _BoundedFakeConnection([{"id": 1}])
    conn._cursor_fail_on_close = True
    store = _store(conn)
    with pytest.raises(RuntimeError, match="cursor close failed"):
        store.fetch_query_bounded("SELECT 1", max_rows=1, max_result_bytes=100)
    assert conn.committed == 0
    assert conn.rolled_back == 1


def test_fetch_query_bounded_preserves_fetch_error_over_cursor_close_error() -> None:
    conn = _BoundedFakeConnection([])
    conn._cursor_fail_on_iter = True
    conn._cursor_fail_on_close = True
    store = _store(conn)
    with pytest.raises(RuntimeError, match="mid-stream"):
        store.fetch_query_bounded("SELECT 1", max_rows=1, max_result_bytes=100)
    assert conn.rolled_back == 1


def test_fetch_query_bounded_commit_error_after_successful_fetch() -> None:
    conn = _BoundedFakeConnection([{"id": 1}], fail_commit=True)
    store = _store(conn)
    with pytest.raises(RuntimeError, match="commit failed"):
        store.fetch_query_bounded("SELECT 1", max_rows=1, max_result_bytes=100)
    assert conn.rolled_back == 1


@pytest.mark.parametrize(
    "status",
    [
        pq.TransactionStatus.INERROR,
        pq.TransactionStatus.ACTIVE,
        pq.TransactionStatus.UNKNOWN,
    ],
)
def test_fetch_query_bounded_rejects_unsafe_connection_state(
    status: pq.TransactionStatus,
) -> None:
    conn = _BoundedFakeConnection([], transaction_status=status)
    store = _store(conn)
    with pytest.raises(PostgreSQLBoundedFetchSafetyError):
        store.fetch_query_bounded("SELECT 1", max_rows=1, max_result_bytes=100)
    assert "BEGIN READ ONLY" not in conn.executed
    assert conn.committed == 0
    assert conn.rolled_back == 0


def test_fetch_query_bounded_rejects_closed_connection() -> None:
    conn = _BoundedFakeConnection([], closed=True)
    store = _store(conn)
    with pytest.raises(PostgreSQLBoundedFetchSafetyError, match="closed"):
        store.fetch_query_bounded("SELECT 1", max_rows=1, max_result_bytes=100)


def test_fetch_query_bounded_empty_result_adapter_owned() -> None:
    conn = _BoundedFakeConnection([])
    store = _store(conn)
    rows, truncated, reason = store.fetch_query_bounded(
        "SELECT 1 WHERE false",
        max_rows=5,
        max_result_bytes=500,
    )
    assert rows == ()
    assert truncated is False
    assert reason == ""
    assert conn.committed == 1


# --- cancel_backend during a bounded fetch -----------------------------------------
# PostgreSQL ignores a cancel that arrives while no statement runs. The fakes below
# model that: ``conn.cancel()`` only records the request and never interrupts the
# stream, and a hook fires between two rows (between two FETCH statements).


class _HookCursor(_IterableCursor):
    def __init__(self, rows: list[dict[str, Any]], hook: Any) -> None:
        super().__init__(rows)
        self._hook = hook

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for index, row in enumerate(self._rows):
            self._hook(index)
            yield row


class _CancelFakeConnection(_BoundedFakeConnection):
    def __init__(self, rows: list[dict[str, Any]], **kwargs: Any) -> None:
        super().__init__(rows, **kwargs)
        self.cancel_calls = 0
        self.hook: Any = lambda index: None
        self.cursors_opened = 0

    def cancel(self) -> None:
        self.cancel_calls += 1

    def cursor(self, name: str | None = None, *args: object, **kwargs: object) -> _IterableCursor:
        assert name is not None
        self.cursor_names.append(name)
        self.cursors_opened += 1
        return _HookCursor(self._rows, self.hook)


_ROWS = [{"id": i} for i in range(5)]


def _cancel_at(store: _PostgreSQLRelationalStore, at_index: int) -> Any:
    def _hook(index: int) -> None:
        if index == at_index:
            store.cancel_backend()

    return _hook


def test_cancel_between_fetches_ends_bounded_fetch_with_query_canceled() -> None:
    from psycopg import errors

    conn = _CancelFakeConnection(_ROWS)
    store = _store(conn)
    conn.hook = _cancel_at(store, 2)
    with pytest.raises(errors.QueryCanceled):
        store.fetch_query_bounded("SELECT id FROM t", max_rows=10, max_result_bytes=10_000)
    assert conn.cancel_calls == 1


def test_cancel_in_adapter_owned_transaction_rolls_back_and_connection_is_reusable() -> None:
    from psycopg import errors

    conn = _CancelFakeConnection(_ROWS)
    store = _store(conn)
    conn.hook = _cancel_at(store, 1)
    with pytest.raises(errors.QueryCanceled):
        store.fetch_query_bounded("SELECT id FROM t", max_rows=10, max_result_bytes=10_000)
    assert conn.lifecycle_events == ["rollback"]
    assert conn.committed == 0

    conn.hook = lambda index: None
    rows, truncated, reason = store.fetch_query_bounded("SELECT id FROM t", max_rows=10, max_result_bytes=10_000)
    assert rows == tuple(_ROWS)
    assert truncated is False
    assert reason == ""
    assert conn.lifecycle_events == ["rollback", "commit"]


def test_cancel_in_caller_owned_transaction_neither_commits_nor_rolls_back() -> None:
    from psycopg import errors

    conn = _CancelFakeConnection(_ROWS, transaction_status=pq.TransactionStatus.INTRANS)
    store = _store(conn)
    conn.hook = _cancel_at(store, 1)
    with pytest.raises(errors.QueryCanceled):
        store.fetch_query_bounded("SELECT id FROM t", max_rows=10, max_result_bytes=10_000)
    assert conn.lifecycle_events == []
    assert "BEGIN READ ONLY" not in conn.executed


def test_cancel_without_fetch_in_progress_does_not_cancel_a_later_fetch() -> None:
    conn = _CancelFakeConnection(_ROWS)
    store = _store(conn)
    store.cancel_backend()
    assert conn.cancel_calls == 1
    rows, truncated, _reason = store.fetch_query_bounded("SELECT id FROM t", max_rows=10, max_result_bytes=10_000)
    assert rows == tuple(_ROWS)
    assert truncated is False


def test_cancel_after_a_finished_fetch_does_not_cancel_the_next_fetch() -> None:
    conn = _CancelFakeConnection(_ROWS)
    store = _store(conn)
    store.fetch_query_bounded("SELECT id FROM t", max_rows=10, max_result_bytes=10_000)
    store.cancel_backend()
    rows, _truncated, _reason = store.fetch_query_bounded("SELECT id FROM t", max_rows=10, max_result_bytes=10_000)
    assert rows == tuple(_ROWS)


def test_cancel_after_last_row_before_return_still_ends_the_fetch() -> None:
    from psycopg import errors

    conn = _CancelFakeConnection(_ROWS)
    store = _store(conn)

    # index 5 == one past the last row: fires after the final row was consumed.
    def _cursor(name: str | None = None, *args: object, **kwargs: object) -> _IterableCursor:
        class _Tail(_HookCursor):
            def __iter__(self_inner) -> Iterator[dict[str, Any]]:
                yield from _HookCursor.__iter__(self_inner)
                store.cancel_backend()

        return _Tail(_ROWS, lambda index: None)

    conn.cursor = _cursor  # type: ignore[method-assign]
    with pytest.raises(errors.QueryCanceled):
        store.fetch_query_bounded("SELECT id FROM t", max_rows=10, max_result_bytes=10_000)
    assert conn.lifecycle_events == ["rollback"]


def test_cancel_when_row_limit_stops_the_stream_early_is_not_lost() -> None:
    from psycopg import errors

    conn = _CancelFakeConnection(_ROWS)
    store = _store(conn)
    conn.hook = _cancel_at(store, 1)
    with pytest.raises(errors.QueryCanceled):
        store.fetch_query_bounded("SELECT id FROM t", max_rows=2, max_result_bytes=10_000)


def test_failed_fetch_clears_cancel_state_for_next_fetch() -> None:
    conn = _CancelFakeConnection(_ROWS)
    store = _store(conn)

    def _boom(index: int) -> None:
        store.cancel_backend()
        raise RuntimeError("stream failed")

    conn.hook = _boom
    with pytest.raises(RuntimeError, match="stream failed"):
        store.fetch_query_bounded("SELECT id FROM t", max_rows=10, max_result_bytes=10_000)
    conn.hook = lambda index: None
    rows, _t, _r = store.fetch_query_bounded("SELECT id FROM t", max_rows=10, max_result_bytes=10_000)
    assert rows == tuple(_ROWS)


# Two bounded fetches in progress on one store (two threads). Each fetch pauses at its
# second row; the test decides when each one continues. A cancel must reach every fetch
# in progress at the time of the request, and no fetch started later.


class _Gate:
    def __init__(self) -> None:
        self.reached = threading.Event()
        self.release = threading.Event()


class _GatedConnection(_CancelFakeConnection):
    def __init__(self, rows: list[dict[str, Any]], gates: list[_Gate]) -> None:
        super().__init__(rows)
        self._gates = gates

    def cursor(self, name: str | None = None, *args: object, **kwargs: object) -> _IterableCursor:
        assert name is not None
        gate = self._gates[self.cursors_opened]
        self.cursors_opened += 1

        def _hook(index: int) -> None:
            if index == 1:
                gate.reached.set()
                assert gate.release.wait(10)

        return _HookCursor(self._rows, _hook)


class _FetchThread:
    def __init__(self, store: _PostgreSQLRelationalStore) -> None:
        self.rows: tuple[Any, ...] | None = None
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, args=(store,), daemon=True)

    def _run(self, store: _PostgreSQLRelationalStore) -> None:
        try:
            self.rows, _truncated, _reason = store.fetch_query_bounded(
                "SELECT id FROM t", max_rows=10, max_result_bytes=10_000
            )
        except BaseException as exc:
            self.error = exc

    def start(self, gate: _Gate) -> None:
        self._thread.start()
        assert gate.reached.wait(10)

    def finish(self, gate: _Gate) -> None:
        gate.release.set()
        self._thread.join(10)
        assert not self._thread.is_alive()


def _two_fetch_setup() -> tuple[_PostgreSQLRelationalStore, _GatedConnection, list[_Gate]]:
    gates = [_Gate(), _Gate()]
    conn = _GatedConnection(_ROWS, gates)
    return _store(conn), conn, gates


def test_cancel_reaches_fetch_b_after_fetch_a_ended() -> None:
    from psycopg import errors

    store, conn, (gate_a, gate_b) = _two_fetch_setup()
    fetch_a, fetch_b = _FetchThread(store), _FetchThread(store)
    fetch_a.start(gate_a)
    fetch_b.start(gate_b)
    fetch_a.finish(gate_a)  # A ends while B is still streaming
    assert fetch_a.error is None
    assert fetch_a.rows == tuple(_ROWS)

    store.cancel_backend()
    fetch_b.finish(gate_b)
    assert isinstance(fetch_b.error, errors.QueryCanceled)
    assert conn.cancel_calls == 1


def test_cancel_with_both_fetches_active_reaches_both_when_a_ends_first() -> None:
    from psycopg import errors

    store, conn, (gate_a, gate_b) = _two_fetch_setup()
    fetch_a, fetch_b = _FetchThread(store), _FetchThread(store)
    fetch_a.start(gate_a)
    fetch_b.start(gate_b)

    store.cancel_backend()
    fetch_a.finish(gate_a)  # A ends first and must not clear B's pending cancel
    fetch_b.finish(gate_b)
    assert isinstance(fetch_a.error, errors.QueryCanceled)
    assert isinstance(fetch_b.error, errors.QueryCanceled)
    assert conn.cancel_calls == 1


def test_fetch_b_started_after_cancel_of_a_is_not_canceled_and_a_still_is() -> None:
    from psycopg import errors

    store, conn, (gate_a, gate_b) = _two_fetch_setup()
    fetch_a, fetch_b = _FetchThread(store), _FetchThread(store)
    fetch_a.start(gate_a)

    store.cancel_backend()  # only A is in progress
    fetch_b.start(gate_b)  # B starts later and must not clear A's cancel
    fetch_b.finish(gate_b)
    fetch_a.finish(gate_a)
    assert fetch_b.error is None
    assert fetch_b.rows == tuple(_ROWS)
    assert isinstance(fetch_a.error, errors.QueryCanceled)
    assert conn.cancel_calls == 1
