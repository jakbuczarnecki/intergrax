# © Artur Czarnecki. All rights reserved.

"""The shipped identity adapter accepts only tokens issued for this application.

The provider is an HTTP double whose ``/userinfo`` vouches for every token, as a real one does for a
token of another application: what is refused here is refused by the host, not by the provider.
"""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from typing import Any

import pytest
from fastapi.testclient import TestClient

from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.serving.api_v1 import route_path

pytestmark = pytest.mark.unit

_AUDIENCE = "scenario-studio"


class _UserInfo(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = json.dumps({"sub": "user-1", "tenant_id": "tenant-a", "org_id": "tenant-a"}).encode()
        self.send_response(200 if self.path == "/userinfo" else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        """No request line, and so no token, in the test output."""


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    server = HTTPServer(("127.0.0.1", 0), _UserInfo)
    Thread(target=server.serve_forever, daemon=True).start()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("INTERGRAX_AUTH0_URL", f"http://127.0.0.1:{server.server_port}")
        app = create_scenario_studio_application(
            settings=ScenarioStudioApplicationSettings(
                include_mcp=False, host_tenant_id="tenant-a", identity_provider="auth0", token_audience=_AUDIENCE
            )
        )
        with TestClient(app) as started:
            yield started
    server.shutdown()
    server.server_close()


def _token(**changes: Any) -> str:
    claims = {"sub": "user-1", "aud": _AUDIENCE, "exp": int(time.time()) + 600, **changes}
    kept = {name: value for name, value in claims.items() if value is not None}
    parts = [json.dumps(part).encode() for part in ({"alg": "RS256"}, kept)]
    return ".".join([*(base64.urlsafe_b64encode(part).rstrip(b"=").decode() for part in parts), "c2ln"])


def _status(client: TestClient, token: str) -> int:
    headers = {"Authorization": f"Bearer {token}"}
    return client.post(route_path("sfx.validate"), content=b"{}", headers=headers).status_code


@pytest.mark.parametrize("audience", [_AUDIENCE, ["https://idp.example.test/userinfo", _AUDIENCE]])
def test_a_token_for_this_application_reaches_the_operation(client: TestClient, audience: object) -> None:
    assert _status(client, _token(aud=audience)) == 422


@pytest.mark.parametrize(
    "token",
    [
        _token(aud="another-application"),
        _token(aud=["another-application"]),
        _token(aud=f"{_AUDIENCE}-admin"),
        _token(aud=None),
        _token(exp=int(time.time()) - 1),
        _token(exp=None),
        _token(exp="later"),
        "opaque-access-token",
        "a.b.c",
    ],
    ids=["foreign", "foreign_list", "prefix", "no_audience", "expired", "no_expiry", "bad_expiry", "opaque", "garbage"],
)
def test_a_token_the_provider_accepts_for_something_else_is_refused(client: TestClient, token: str) -> None:
    assert _status(client, token) == 401
