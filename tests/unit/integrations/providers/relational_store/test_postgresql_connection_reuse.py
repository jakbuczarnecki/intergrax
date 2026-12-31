# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Connection reuse of the PostgreSQL connection provider, without a live server."""

from __future__ import annotations

import gc
import socket
import threading
import time
from collections.abc import Sequence
from typing import Any

import pytest
from intergrax.integrations.providers.relational_store.postgresql import session as session_module
from intergrax.integrations.providers.relational_store.postgresql.config import (
    PostgreSQLIntegrationConfig,
)
from intergrax.integrations.providers.relational_store.postgresql.session import (
    PostgreSQLConnectionProvider,
)

pytestmark = pytest.mark.unit


class _Connection:
    def __init__(self) -> None:
        self.executed: list[Any] = []
        self.rolled_back = 0
        self.committed = 0
        self.closed = False
        self.broken = False
        self.autocommit = False
        self.dead = False
        self.fail_rollback = False

    def execute(self, sql: Any, params: Sequence[Any] = ()) -> None:
        if self.dead:
            raise ConnectionError("server closed the connection")
        self.executed.append(sql if isinstance(sql, str) else "search_path")

    def commit(self) -> None:
        if self.dead:
            raise ConnectionError("acknowledgement lost")
        self.committed += 1

    def rollback(self) -> None:
        if self.fail_rollback:
            raise ConnectionError("rollback failed")
        self.rolled_back += 1

    def close(self) -> None:
        self.closed = True


class _Factory:
    def __init__(self) -> None:
        self.opened: list[_Connection] = []

    def __call__(self) -> _Connection:
        self.opened.append(_Connection())
        return self.opened[-1]


def _provider(*, reuse: bool = True, dsn: str = "postgresql://localhost/test"):
    factory = _Factory()
    provider = PostgreSQLConnectionProvider(
        PostgreSQLIntegrationConfig(dsn=dsn),
        connection_factory=factory,
        reuse_idle_connections=reuse,
    )
    return provider, factory


def _use(provider: PostgreSQLConnectionProvider, statement: str = "SELECT 1") -> None:
    with provider.connection() as session:
        session.execute(statement)


def test_default_provider_opens_and_closes_one_connection_per_use() -> None:
    provider, factory = _provider(reuse=False)

    for _ in range(3):
        _use(provider)

    assert [c.closed for c in factory.opened] == [True, True, True]


def test_returned_connection_is_rolled_back_and_reused() -> None:
    provider, factory = _provider()

    _use(provider)
    _use(provider)

    assert len(factory.opened) == 1
    assert factory.opened[0].rolled_back == 2
    assert factory.opened[0].committed == 0
    assert factory.opened[0].executed == ["search_path", "SELECT 1"] * 2


@pytest.mark.parametrize("attribute", ["closed", "broken", "autocommit", "fail_rollback"])
def test_unusable_connection_is_not_returned(attribute: str) -> None:
    provider, factory = _provider()

    with provider.connection():
        setattr(factory.opened[0], attribute, True)
    _use(provider)

    assert len(factory.opened) == 2
    assert factory.opened[0].closed


def test_dead_idle_connection_is_replaced_before_the_callers_statement() -> None:
    provider, factory = _provider()
    with provider.connection(), provider.connection():
        pass
    for connection in factory.opened:
        connection.dead = True

    _use(provider, "INSERT")

    assert len(factory.opened) == 3
    assert [c.closed for c in factory.opened] == [True, True, False]
    assert factory.opened[2].executed == ["search_path", "INSERT"]
    assert all("INSERT" not in c.executed for c in factory.opened[:2])


@pytest.mark.parametrize("step", ["execute", "commit"])
def test_failure_in_the_callers_work_is_raised_and_never_replayed(step: str) -> None:
    provider, factory = _provider()
    calls = 0

    with pytest.raises(ConnectionError), provider.transaction() as session:
        calls += 1
        session.execute("INSERT")
        factory.opened[0].dead = True
        if step == "execute":
            session.execute("INSERT")

    assert calls == 1
    assert len(factory.opened) == 1
    assert factory.opened[0].executed.count("INSERT") == 1
    assert factory.opened[0].closed


def test_threads_never_share_a_connection_and_idle_set_is_bounded() -> None:
    provider, factory = _provider()
    workers = session_module._MAX_IDLE_CONNECTIONS + 3
    barrier = threading.Barrier(workers, timeout=10)
    seen: list[Any] = []

    def hold() -> None:
        with provider.connection() as session:
            seen.append(session._connection)
            barrier.wait()

    for _ in range(2):
        seen.clear()
        threads = [threading.Thread(target=hold) for _ in range(workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len({id(c) for c in seen}) == workers
        assert sum(not c.closed for c in factory.opened) == session_module._MAX_IDLE_CONNECTIONS


def test_close_releases_idle_and_borrowed_and_provider_stays_usable() -> None:
    provider, factory = _provider()
    with provider.connection():
        _use(provider)
        provider.close_idle_connections()
        assert factory.opened[1].closed

    assert factory.opened[0].closed
    _use(provider)
    _use(provider)
    assert len(factory.opened) == 3


def test_close_while_a_connection_is_being_returned_leaves_nothing_idle(monkeypatch) -> None:
    provider, factory = _provider()
    check = session_module._rolled_back

    def close_after_the_generation_check(*args: Any) -> bool:
        provider.close_idle_connections()
        return check(*args)

    monkeypatch.setattr(session_module, "_rolled_back", close_after_the_generation_check)
    _use(provider)

    assert factory.opened[0].closed


def test_close_right_after_the_borrow_closes_that_connection_on_return(monkeypatch) -> None:
    provider, factory = _provider()
    borrow = provider._borrow

    def borrow_then_close(pool: Any) -> Any:
        connection = borrow(pool)
        provider.close_idle_connections()
        return connection

    monkeypatch.setattr(provider, "_borrow", borrow_then_close)
    _use(provider)

    assert factory.opened[0].closed


def test_connection_of_another_process_is_neither_reused_nor_closed(monkeypatch) -> None:
    provider, factory = _provider()
    _use(provider)
    child_pid = session_module.os.getpid() + 1
    monkeypatch.setattr(session_module.os, "getpid", lambda: child_pid)
    monkeypatch.setattr(session_module, "_INHERITED_CONNECTIONS", [])

    _use(provider)

    assert len(factory.opened) == 2
    assert not factory.opened[0].closed
    assert session_module._INHERITED_CONNECTIONS == [factory.opened[0]]


def test_idle_connection_past_its_age_is_closed(monkeypatch) -> None:
    provider, factory = _provider()
    _use(provider)
    later = time.monotonic() + session_module._MAX_IDLE_SECONDS + 1
    monkeypatch.setattr(session_module.time, "monotonic", lambda: later)

    _use(provider)

    assert [c.closed for c in factory.opened] == [True, False]


def test_garbage_collected_provider_closes_its_idle_connections() -> None:
    provider, factory = _provider()
    _use(provider)

    del provider
    gc.collect()

    assert factory.opened[0].closed


def test_check_of_a_silent_server_ends_at_the_timeout() -> None:
    near, far = socket.socketpair()

    class _SilentPGconn:
        socket = near.fileno()

        def send_query(self, query: bytes) -> None:
            assert query == b"DISCARD ALL"

        def flush(self) -> int:
            return 0

        def consume_input(self) -> None:
            pass

        def is_busy(self) -> bool:
            return True

    with near, far:
        started = time.monotonic()
        assert session_module._session_reset_answered(_SilentPGconn(), 0.2) is False

    assert 0.15 <= time.monotonic() - started < 5


@pytest.mark.parametrize(
    ("query", "expected"),
    [("", 10.0), ("?connect_timeout=7", 7.0), ("?connect_timeout=1", 2.0)],
)
def test_check_time_limit_follows_connect_timeout(query: str, expected: float, monkeypatch) -> None:
    monkeypatch.delenv("PGCONNECT_TIMEOUT", raising=False)
    provider, _ = _provider(dsn=f"postgresql://localhost/test{query}")

    assert provider._reuse_check_seconds() == expected
