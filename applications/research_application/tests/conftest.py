# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path

import pytest
from testing_support.research_llm_test_support import configured_research_llm

_RESEARCH_HARNESS_API_KEY = "gate-test-harness-key"
_DIAGNOSTIC_CURSOR_SECRET = "unit-test-diagnostic-problem-list-cursor-secret"

__all__ = ["configured_research_llm"]


@pytest.fixture(autouse=True)
def _research_harness_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", _RESEARCH_HARNESS_API_KEY)
    monkeypatch.setenv(
        "INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET",
        _DIAGNOSTIC_CURSOR_SECRET,
    )


@pytest.fixture(autouse=True)
def _research_product_vector_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Operator-required settings of the product host, with explicit test values."""
    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("INTERGRAX_QDRANT_TENANT_ID", "research-test-tenant")
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
