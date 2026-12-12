# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path

import pytest

_LEGAL_HARNESS_API_KEY = "gate-test-harness-key"


@pytest.fixture(autouse=True)
def _legal_harness_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", _LEGAL_HARNESS_API_KEY)


@pytest.fixture(autouse=True)
def _legal_product_vector_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Operator-required settings of the product host, with explicit test values."""
    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("INTERGRAX_QDRANT_TENANT_ID", "legal-test-tenant")
    monkeypatch.setenv("LEGAL_OBSERVABILITY_OTLP_ENDPOINT", "http://127.0.0.1:4317")
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    monkeypatch.setenv("INTERGRAX_INTEGRATION_NOTIFICATION_CHANNEL", "log")
    monkeypatch.setenv("INTERGRAX_INBOUND_VERIFIER", "slack")
    monkeypatch.setenv("INTERGRAX_SLACK_SIGNING_SECRET", "synthetic-test-secret")
    monkeypatch.setenv("INTERGRAX_SLACK_VERIFY_SIGNATURE", "true")
