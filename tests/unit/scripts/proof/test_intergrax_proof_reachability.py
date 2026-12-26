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
from scripts.proof import dg001b_r5_qualification_support as dg001b_support
from scripts.proof import dg001d_r4_qualification_support as dg001d_support
from scripts.proof import intergrax_proof_reachability as reachability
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


@pytest.mark.parametrize(
    ("redis_url", "endpoint"),
    [
        ("redis://127.0.0.1:6380/0", ("127.0.0.1", 6380)),
        ("redis://cache.invalid/0", ("cache.invalid", 6379)),
        (f"redis://:{_PASSWORD}@cache.invalid:6380/0", ("cache.invalid", 6380)),
        (f"rediss://user:{_PASSWORD}@cache.invalid:6380/0", ("cache.invalid", 6380)),
        (f"redis://127.0.0.1:{_PASSWORD}/0", None),
    ],
)
@pytest.mark.parametrize("support", [dg001b_support, dg001d_support])
def test_preflight_probes_the_configured_redis_and_never_echoes_its_password(
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    support: object,
    redis_url: str,
    endpoint: tuple[str, int] | None,
) -> None:
    probed: list[tuple[str, int]] = []

    def record(host: str, port: int, timeout_seconds: float = 2.0) -> bool:
        probed.append((host, port))
        return True

    monkeypatch.setattr(reachability, "tcp_reachable", record)
    monkeypatch.setattr(support, "tcp_reachable", record)
    monkeypatch.setattr(support, "http_reachable", lambda _url: True)
    status = support.evaluate_prerequisites(  # type: ignore[attr-defined]
        mongodb_uri="mongodb://mongo.invalid",
        mongodb_database="db",
        mongodb_collection="collection",
        elasticsearch_url="http://127.0.0.1:9200",
        redis_url=redis_url,
        qdrant_url="http://127.0.0.1:6333",
    )
    assert status.redis_reachable is (endpoint is not None)
    assert probed[1:] == ([endpoint] if endpoint else [])
    captured = capfd.readouterr()
    assert _PASSWORD not in captured.out + captured.err


@pytest.mark.parametrize("host", ["cache..invalid", "a" * 64 + ".invalid"])
def test_host_name_that_cannot_be_encoded_is_unreachable(host: str) -> None:
    assert reachability.tcp_reachable(host, 6379) is False
    assert reachability.redis_reachable(f"redis://:{_PASSWORD}@{host}/0") is False


@pytest.mark.parametrize("authority", [f"user:{_PASSWORD}@127.0.0.1", f"127.0.0.1:{_PASSWORD}"])
def test_observability_query_never_echoes_a_url_password(authority: str, capfd: pytest.CaptureFixture[str]) -> None:
    evidence = dg001b_support.query_observability_export(
        elasticsearch_url=f"http://{authority}",
        index="index",
        event_id="event",
        marker="marker",
    )
    assert evidence is None
    captured = capfd.readouterr()
    assert _PASSWORD not in captured.out + captured.err
