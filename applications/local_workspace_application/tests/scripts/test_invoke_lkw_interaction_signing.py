# © Artur Czarnecki. All rights reserved.

"""The OS interaction client signs requests the product Slack verifier accepts."""

from __future__ import annotations

import importlib.util
import secrets
import sys
from pathlib import Path
from types import ModuleType

import pytest
from intergrax.runtime.interactions.verification.slack_signature import SlackSignatureVerifier

pytestmark = pytest.mark.unit

_CLIENT = Path(__file__).resolve().parents[2] / "scripts" / "invoke-lkw-interaction.py"


def _load_client() -> ModuleType:
    spec = importlib.util.spec_from_file_location("lkw_interaction_client", _CLIENT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_signature_is_accepted_by_the_product_verifier(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = secrets.token_hex(32)
    monkeypatch.setenv("INTERGRAX_SLACK_SIGNING_SECRET", secret)
    body = '{"message":"zażółć"}'.encode()

    headers = _load_client().build_signature_headers(body)

    verifier = SlackSignatureVerifier(signing_secret=secret, enabled=True)
    verifier.verify(headers=headers, body=body)
    with pytest.raises(ValueError, match="invalid Slack signature"):
        verifier.verify(headers=headers, body=body + b" ")


def test_request_is_unsigned_without_a_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INTERGRAX_SLACK_SIGNING_SECRET", raising=False)

    assert _load_client().build_signature_headers(b"{}") == {}
