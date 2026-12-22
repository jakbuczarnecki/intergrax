# © Artur Czarnecki. All rights reserved.

"""Loopback OTLP/HTTP collector for proofs that execute hosts.

Critical runtime events fail closed when their export fails, and the package gate
qualification endpoint only satisfies assembly validation, so an executing proof
needs an endpoint that accepts the export.
"""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _AcceptingOtlpHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return None


def start_loopback_otlp_collector() -> str:
    """Start the collector and return its logs endpoint.

    The server is never shut down: hosts flush their batch exporters at interpreter exit.
    """
    server = ThreadingHTTPServer(("127.0.0.1", 0), _AcceptingOtlpHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}/v1/logs"
