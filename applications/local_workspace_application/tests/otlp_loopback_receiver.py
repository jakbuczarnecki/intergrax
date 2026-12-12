# © Artur Czarnecki. All rights reserved.

"""Loopback OTLP/HTTP log receiver for tests that execute work on a strict LKW host.

The strict profile fails closed when a critical runtime event cannot be exported, so such
tests need an endpoint that accepts the batch.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest


class _AcceptingOtlpHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return None


@contextmanager
def serve_otlp_loopback() -> Iterator[str]:
    """Serve on an ephemeral loopback port and yield the logs endpoint URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _AcceptingOtlpHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1/logs"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def otlp_loopback_endpoint() -> Iterator[str]:
    with serve_otlp_loopback() as endpoint:
        yield endpoint
