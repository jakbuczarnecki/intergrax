# © Artur Czarnecki. All rights reserved.

"""Integration fixtures for agent distribution proofs."""

from __future__ import annotations

import pytest
from testing_support import canonical_agent_lifecycle_composition
from testing_support.loopback_otlp_collector import start_loopback_otlp_collector

_CURSOR_SECRET_ENV = "INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET"
_CURSOR_SECRET_VALUE = "stage15-integration-diagnostic-problem-list-cursor-secret"


@pytest.fixture(autouse=True)
def _diagnostic_problem_list_cursor_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_CURSOR_SECRET_ENV, _CURSOR_SECRET_VALUE)


@pytest.fixture(scope="session")
def _otlp_collector_endpoint() -> str:
    return start_loopback_otlp_collector()


@pytest.fixture
def loopback_otlp_collector(
    monkeypatch: pytest.MonkeyPatch,
    _otlp_collector_endpoint: str,
) -> str:
    """Give executing proof hosts a real collector."""
    monkeypatch.setattr(
        canonical_agent_lifecycle_composition,
        "PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT",
        _otlp_collector_endpoint,
    )
    return _otlp_collector_endpoint
