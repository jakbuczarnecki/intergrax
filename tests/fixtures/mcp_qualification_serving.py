# © Artur Czarnecki. All rights reserved.

"""Serving helper for the MCP qualification subprocess servers (imported as a script sibling)."""

from __future__ import annotations

import contextlib
import socket
from collections.abc import Iterator

import uvicorn


class _HardStopServer(uvicorn.Server):
    """Keep the default signal dispositions: ``terminate()`` ends a hung server at once, as on Windows.

    Uvicorn's graceful shutdown waits for in-flight requests, which the hang and late-result modes never
    finish in time.
    """

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


def serve_announcing_port(app: object) -> None:
    """Listen on a free loopback port, print it, then serve ``app`` on that same socket.

    The socket listens before the port is printed, so a client that connects right after reading the
    port is queued instead of refused.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        print(sock.getsockname()[1], flush=True)
        _HardStopServer(uvicorn.Config(app, log_level="error")).run(sockets=[sock])
