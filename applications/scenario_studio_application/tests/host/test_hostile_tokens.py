# © Artur Czarnecki. All rights reserved.

"""Expired, forged, unsigned and foreign bearer tokens fail closed at both doors of the started host.

The identity provider is a named double of the vendor, but it verifies real RS256 signatures and
claims, so each token is refused for its own reason and not because a string is unknown.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Sequence
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from intergrax.integrations.contracts.identity_provider import IdentityTenant, IdentityUser

from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.serving.api_v1 import route_path

pytestmark = pytest.mark.unit

_ISSUER = "https://issuer.example.test"
_AUDIENCE = "scenario-studio"
_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)

_CLIENT = {"name": "t", "version": "1"}


class SignedTokenProvider:
    """Accepts only an unexpired RS256 token of the issuer for this audience."""

    def verify_token(self, token: str) -> IdentityUser:
        claims = jwt.decode(
            token,
            _KEY.public_key(),
            algorithms=["RS256"],
            audience=_AUDIENCE,
            issuer=_ISSUER,
            options={"require": ["exp", "sub"]},
        )
        return IdentityUser(user_id=claims["sub"], tenant_id=claims["tenant"])

    def userinfo(self, token: str) -> IdentityUser:
        return self.verify_token(token)

    def list_tenants(self, *, limit: int = 50) -> Sequence[IdentityTenant]:
        return ()


def signed_token(key: Any = _KEY, algorithm: str = "RS256", **changes: Any) -> str:
    claims = {
        "iss": _ISSUER,
        "aud": _AUDIENCE,
        "sub": "user-1",
        "tenant": "tenant-a",
        "exp": int(time.time()) + 600,
        **changes,
    }
    return jwt.encode({name: value for name, value in claims.items() if value is not None}, key, algorithm=algorithm)


def _payload_swapped() -> str:
    header, _, signature = signed_token().split(".")
    _, payload, _ = signed_token(sub="user-2").split(".")
    return ".".join((header, payload, signature))


HOSTILE = {
    "expired": lambda: signed_token(exp=int(time.time()) - 600),
    "never_expires": lambda: signed_token(exp=None),
    "signed_with_another_key": lambda: signed_token(_OTHER_KEY),
    "payload_changed_after_signing": _payload_swapped,
    "unsigned": lambda: signed_token(None, "none"),
    "another_audience": lambda: signed_token(aud="another-application"),
    "another_issuer": lambda: signed_token(iss="https://another.example.test"),
}


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    pytest.importorskip("fastmcp")
    settings = ScenarioStudioApplicationSettings(include_mcp=True, host_tenant_id="tenant-a")
    app = create_scenario_studio_application(settings=settings, identity_provider=SignedTokenProvider())
    with TestClient(app) as started:
        yield started


def over_mcp(client: TestClient, token: str, call: str | None = None) -> dict[str, Any]:
    """The answer to one tool call, ``sfx_validate`` by default, from the session start on.

    ``call`` is the text of ``params`` as the client writes it.
    """
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json, text/event-stream"}

    def send(message: dict[str, Any]) -> Any:
        return client.post("/mcp", json={"jsonrpc": "2.0", **message}, headers=headers)

    opened = send(
        {
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": _CLIENT},
        }
    )
    if opened.status_code != 200:
        return {"status": opened.status_code}
    if session := opened.headers.get("mcp-session-id"):
        headers["mcp-session-id"] = session
    send({"method": "notifications/initialized"})
    params = call or '{"name": "sfx_validate", "arguments": {"content": "{}"}}'
    text = '{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": ' + params + "}"
    called = client.post("/mcp", content=text, headers={**headers, "Content-Type": "application/json"})
    text = called.text
    if text.lstrip().startswith("{"):
        return json.loads(text)
    return json.loads(next(line[5:] for line in text.splitlines() if line.startswith("data:")))


def test_a_valid_token_reaches_the_operation_through_both_doors(client: TestClient) -> None:
    headers = {"Authorization": f"Bearer {signed_token()}"}

    assert client.post(route_path("sfx.validate"), content=b"{}", headers=headers).status_code == 422
    assert "sfx.error" in json.dumps(over_mcp(client, signed_token()))


@pytest.mark.parametrize("case", HOSTILE)
def test_a_hostile_token_is_refused_on_the_api(client: TestClient, case: str) -> None:
    response = client.post(
        route_path("sfx.validate"), content=b"{}", headers={"Authorization": f"Bearer {HOSTILE[case]()}"}
    )

    assert response.status_code == 401


@pytest.mark.parametrize("case", HOSTILE)
def test_a_hostile_token_reaches_no_operation_over_mcp(client: TestClient, case: str) -> None:
    answer = json.dumps(over_mcp(client, HOSTILE[case]()))

    assert "sfx.error" not in answer
    assert "MCP_PRINCIPAL_REQUIRED" in answer
