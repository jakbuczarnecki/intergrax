# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P26 F9: ``cancel_backend`` is bounded and does not pin the cancel lock.

Fake connections only; no real PostgreSQL server was exercised.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.providers.relational_store.postgresql.adapter import (
    _PostgreSQLRelationalStore,
)
from intergrax.integrations.providers.relational_store.postgresql.config import (
    PostgreSQLIntegrationConfig,
)

pytestmark = pytest.mark.unit


class _BlockingCancelConnection:
    def __init__(self) -> None:
        self.cancel_calls = 0
        self.unblock = threading.Event()

    def cancel(self) -> None:
        self.cancel_calls += 1
        self.unblock.wait(10)


class _FailingCancelConnection:
    def cancel(self) -> None:
        raise OSError("cancel transport down")


def _store(conn: Any) -> _PostgreSQLRelationalStore:
    config = PostgreSQLIntegrationConfig(dsn="postgresql://u:p@localhost/db")
    return _PostgreSQLRelationalStore(config, conn)


def test_blocking_cancel_is_bounded_and_releases_the_lock() -> None:
    conn = _BlockingCancelConnection()
    store = _store(conn)
    store._cancel_timeout_seconds = 0.2
    token = store._begin_bounded_fetch()
    results: list[object] = []

    def _cancel() -> None:
        try:
            store.cancel_backend()
            results.append(None)
        except BaseException as exc:
            results.append(exc)

    canceller = threading.Thread(target=_cancel, daemon=True)
    canceller.start()
    canceller.join(3)
    try:
        assert not canceller.is_alive(), "cancel_backend() must not block without bound"
        assert isinstance(results[0], TimeoutError)
        ender = threading.Thread(
            target=lambda: results.append(store._end_bounded_fetch(token)),
            daemon=True,
        )
        ender.start()
        ender.join(3)
        assert not ender.is_alive(), "the cancel lock must not stay held"
        # The running fetch stays flagged, so it ends canceled and never commits.
        assert results[1] is True
    finally:
        conn.unblock.set()


def test_cancel_driver_error_is_raised_to_the_caller() -> None:
    store = _store(_FailingCancelConnection())
    with pytest.raises(OSError, match="cancel transport down"):
        store.cancel_backend()


def test_cancel_with_no_fetch_in_progress_flags_nothing() -> None:
    conn = _BlockingCancelConnection()
    conn.unblock.set()
    store = _store(conn)
    store.cancel_backend()
    assert conn.cancel_calls == 1
    token = store._begin_bounded_fetch()
    assert store._end_bounded_fetch(token) is False


class _RecordingConnection(_BlockingCancelConnection):
    def __init__(self) -> None:
        super().__init__()
        self.statements: list[str] = []
        self.closed = threading.Event()

    def execute(self, sql: str, params: Any = ()) -> None:
        self.statements.append(sql)

    def commit(self) -> None:
        self.statements.append("COMMIT")

    def close(self) -> None:
        self.closed.set()


def test_timed_out_cancel_discards_the_connection_so_no_later_statement_can_hit_the_late_cancel() -> None:
    """ECS-S5-42-P28 F9: the driver cancel may finish late; no later statement may run on that connection."""
    conn = _RecordingConnection()
    store = _store(conn)
    store._cancel_timeout_seconds = 0.2
    try:
        with pytest.raises(TimeoutError):
            store.cancel_backend()
        with pytest.raises(IntegrationConfigurationError):
            store.execute("SELECT 1")
        with pytest.raises(IntegrationConfigurationError):
            store.fetch_all("SELECT 2")
        with pytest.raises(IntegrationConfigurationError):
            store.fetch_query_bounded("SELECT 3", max_rows=1, max_result_bytes=10)
        assert conn.statements == []
        assert conn.closed.wait(3), "the discarded connection is closed best effort"
    finally:
        conn.unblock.set()


def test_successful_cancel_keeps_the_connection() -> None:
    conn = _RecordingConnection()
    conn.unblock.set()
    store = _store(conn)
    store.cancel_backend()
    store.execute("SELECT 1")
    assert conn.statements == ["SELECT 1", "COMMIT"]
    assert not conn.closed.is_set()
