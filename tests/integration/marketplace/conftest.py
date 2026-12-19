# © Artur Czarnecki. All rights reserved.

"""Shared fixtures for marketplace integration proofs."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from testing_support import canonical_agent_lifecycle_composition


class _AcceptingOtlpHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return None


@pytest.fixture(scope="session")
def _otlp_collector_endpoint() -> str:
    # Never shut down: hosts flush their batch exporters at interpreter exit.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _AcceptingOtlpHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}/v1/logs"


@pytest.fixture
def loopback_otlp_collector(
    monkeypatch: pytest.MonkeyPatch,
    _otlp_collector_endpoint: str,
) -> str:
    """Give executing proof hosts a real collector.

    Critical runtime events fail closed when their export fails, and the package
    gate qualification endpoint only satisfies assembly validation.
    """
    monkeypatch.setattr(
        canonical_agent_lifecycle_composition,
        "PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT",
        _otlp_collector_endpoint,
    )
    return _otlp_collector_endpoint
