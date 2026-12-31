# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""The reuse check with the real driver, against an in-process wire-protocol stub (no PostgreSQL)."""

from __future__ import annotations

import socket
import struct
import threading
from contextlib import suppress
from typing import BinaryIO

import pytest
from intergrax.integrations.providers.relational_store.postgresql.config import (
    PostgreSQLIntegrationConfig,
)
from intergrax.integrations.providers.relational_store.postgresql.session import (
    PostgreSQLConnectionProvider,
)

pytest.importorskip("psycopg")

pytestmark = pytest.mark.unit


def _message(kind: bytes, body: bytes) -> bytes:
    return kind + struct.pack("!I", len(body) + 4) + body


class _Server:
    """Answers the simple query protocol and tracks the transaction status."""

    def __init__(self, *, silent_on: str | None = None) -> None:
        self.silent_on = silent_on
        self.queries: list[list[str]] = []
        self.peers: list[socket.socket] = []
        self.workers: list[threading.Thread] = []
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                peer, _ = self.listener.accept()
            except OSError:
                return
            self.peers.append(peer)
            self.queries.append([])
            worker = threading.Thread(target=self._serve, args=(peer, self.queries[-1]), daemon=True)
            self.workers.append(worker)
            worker.start()

    def _serve(self, peer: socket.socket, queries: list[str]) -> None:
        try:
            with peer, peer.makefile("rwb") as stream:
                self._converse(stream, queries)
        except (OSError, ValueError):
            return

    def _converse(self, stream: BinaryIO, queries: list[str]) -> None:
        stream.read(struct.unpack("!I", stream.read(4))[0] - 4)
        stream.write(_message(b"R", struct.pack("!I", 0)))
        for name, value in ((b"client_encoding", b"UTF8"), (b"server_version", b"16.6")):
            stream.write(_message(b"S", name + b"\0" + value + b"\0"))
        status = b"I"
        stream.write(_message(b"Z", status))
        stream.flush()
        while stream.read(1) == b"Q":
            query = stream.read(struct.unpack("!I", stream.read(4))[0] - 4)[:-1].decode()
            queries.append(query)
            if query == self.silent_on:
                continue
            if query.startswith("BEGIN"):
                status = b"T"
            elif query in ("COMMIT", "ROLLBACK"):
                status = b"I"
            stream.write(_message(b"C", query.split()[0].encode() + b"\0"))
            stream.write(_message(b"Z", status))
            stream.flush()

    def drop_clients(self) -> None:
        for peer in self.peers:
            with suppress(OSError):  # already closed by the client
                peer.shutdown(socket.SHUT_RDWR)

    def close(self) -> None:
        self.listener.close()
        for worker in self.workers:
            worker.join(timeout=5)


def _provider(server: _Server, *, connect_timeout: int) -> PostgreSQLConnectionProvider:
    dsn = (
        f"host=127.0.0.1 port={server.port} user=u dbname=d sslmode=disable gssencmode=disable "
        f"connect_timeout={connect_timeout}"
    )
    return PostgreSQLConnectionProvider(
        PostgreSQLIntegrationConfig(dsn=dsn),
        reuse_idle_connections=True,
    )


def test_rollback_on_return_to_a_silent_server_ends_and_keeps_the_callers_result() -> None:
    server = _Server(silent_on="ROLLBACK")
    provider = _provider(server, connect_timeout=2)
    results: list[str] = []

    def read() -> None:
        with provider.connection():
            result = "read"
        results.append(result)

    caller = threading.Thread(target=read, daemon=True)
    try:
        caller.start()
        caller.join(timeout=10)
        assert not caller.is_alive()
        assert results == ["read"]

        server.silent_on = None
        with provider.connection():
            pass
        assert len(server.queries) == 2
    finally:
        server.drop_clients()
        caller.join(timeout=10)
        provider.close_idle_connections()
        server.close()


def test_real_connection_is_reset_and_reused_and_replaced_when_dropped() -> None:
    server = _Server()
    provider = _provider(server, connect_timeout=5)
    try:
        for _ in range(3):
            with provider.connection():
                pass

        assert len(server.queries) == 1
        assert server.queries[0].count("DISCARD ALL") == 2
        assert server.queries[0].count("ROLLBACK") == 3

        server.drop_clients()
        with provider.connection():
            pass

        assert len(server.queries) == 2
    finally:
        provider.close_idle_connections()
        server.close()
