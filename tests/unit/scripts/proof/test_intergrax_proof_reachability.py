# © Artur Czarnecki. All rights reserved.

"""Unit tests for the shared reachability probes."""

from __future__ import annotations

import http.client
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from email.message import Message
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from scripts.proof.intergrax_proof_reachability import http_reachable

_PASSWORD = "probe-password-sentinel"


class _Handler(BaseHTTPRequestHandler):
    seen_authorization: list[str | None] = []

    def do_GET(self) -> None:
        self.seen_authorization.append(self.headers.get("Authorization"))
        self.send_response(int(self.path.strip("/") or "200"))
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture
def server_port() -> Iterator[int]:
    _Handler.seen_authorization = []
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield int(server.server_address[1])
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


@pytest.mark.parametrize(("status", "reachable"), [(200, True), (401, True), (404, True), (500, False), (503, False)])
def test_status_range_matches_the_documented_one(server_port: int, status: int, reachable: bool) -> None:
    assert http_reachable(f"http://127.0.0.1:{server_port}/{status}") is reachable


def test_url_with_credentials_is_probed_without_them(server_port: int) -> None:
    assert http_reachable(f"http://user:{_PASSWORD}@127.0.0.1:{server_port}/") is True
    assert _Handler.seen_authorization == [None]


@pytest.mark.parametrize(
    "url",
    [
        f"http://user:{_PASSWORD}@127.0.0.1:not-a-port/",
        f"http://127.0.0.1:{_PASSWORD}/",
        f"http://[{_PASSWORD}/",
        f"{_PASSWORD}",
    ],
)
def test_malformed_url_is_unreachable_and_never_echoed(url: str, capfd: pytest.CaptureFixture[str]) -> None:
    assert http_reachable(url) is False
    captured = capfd.readouterr()
    assert _PASSWORD not in captured.out + captured.err


@pytest.mark.parametrize(
    "error",
    [
        http.client.RemoteDisconnected("closed"),
        http.client.BadStatusLine("junk"),
        http.client.InvalidURL("bad"),
        ConnectionResetError("reset"),
        TimeoutError("slow"),
        urllib.error.URLError("refused"),
        urllib.error.HTTPError("http://x.invalid/", 502, "bad gateway", Message(), None),
    ],
)
def test_transport_failure_is_unreachable(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def fail(*_args: object, **_kwargs: object) -> object:
        raise error

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    assert http_reachable("http://127.0.0.1:1/") is False
