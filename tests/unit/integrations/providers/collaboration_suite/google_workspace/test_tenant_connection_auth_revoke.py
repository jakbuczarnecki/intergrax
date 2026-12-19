# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Google Workspace remote revocation uses the revocation endpoint and is visible on failure."""

from __future__ import annotations

import json
import logging
import urllib.parse

import pytest
from intergrax.integrations.providers.collaboration_suite.google_workspace import (
    tenant_connection_auth as mod,
)

_FAKE_REFRESH = "fake-refresh-value"


class _FakeResponse:
    def __init__(self, body: bytes = b"") -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _provider() -> mod.GoogleWorkspaceTenantConnectionAuthProvider:
    return mod.GoogleWorkspaceTenantConnectionAuthProvider(
        mod.GoogleWorkspaceOAuthConfig(client_id="cid", client_secret="csecret")
    )


def _bundle() -> str:
    return json.dumps({"access_token": "fake-access", "refresh_token": _FAKE_REFRESH})


@pytest.fixture(autouse=True)
def _no_egress_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mod, "assert_outbound_egress_permitted", lambda url: None)


def test_revoke_posts_form_token_to_revocation_endpoint_with_empty_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, bytes]] = []

    def fake_urlopen(request: object, timeout: float = 0.0) -> _FakeResponse:
        seen.append((request.full_url, request.data))  # type: ignore[attr-defined]
        return _FakeResponse(b"")

    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)
    _provider().revoke_remote_credentials(tenant_id="t", credential_bundle_json=_bundle())
    assert len(seen) == 1
    url, data = seen[0]
    assert url == "https://oauth2.googleapis.com/revoke"
    assert urllib.parse.parse_qs(data.decode()) == {"token": [_FAKE_REFRESH]}


def test_revoke_failure_logs_warning_without_token(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(request: object, timeout: float = 0.0) -> _FakeResponse:
        raise OSError(f"network down {_FAKE_REFRESH}")

    monkeypatch.setattr(mod.urllib.request, "urlopen", boom)
    with caplog.at_level(logging.WARNING, logger=mod.__name__):
        _provider().revoke_remote_credentials(tenant_id="t", credential_bundle_json=_bundle())
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings
    text = " ".join(r.getMessage() for r in warnings)
    assert _FAKE_REFRESH not in text
    assert "fake-access" not in text
    assert "csecret" not in text
