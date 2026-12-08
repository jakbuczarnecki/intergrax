# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
"""Explicit deployment configuration for hook tests that compose a product host."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _product_host_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Product hosts have no implicit vector tenant or embedding provider."""
    monkeypatch.setenv("INTERGRAX_QDRANT_TENANT_ID", "gate-test-tenant")
    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
