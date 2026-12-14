# © Artur Czarnecki. All rights reserved.

"""Explicit STRICT settings and composition for research_application tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI
from testing_support.composed_trust_admission_stub import with_admitting_trust_admission

from research_application.host import main as research_main

_SETTINGS = {
    "RESEARCH_HOST_TENANT_ID": "research-test-tenant",
    "RESEARCH_OBSERVABILITY_OTLP_ENDPOINT": "http://127.0.0.1:4318/v1/logs",
    "RESEARCH_INCLUDE_INTERACTIONS": "false",
    "INTERGRAX_HARNESS_API_KEY": "gate-test-harness-key",
    "INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET": "unit-test-diagnostic-problem-list-cursor-secret",
}


def install_research_strict_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Declare every setting the Research STRICT host requires."""
    for name, value in _SETTINGS.items():
        monkeypatch.setenv(name, value)
    sandbox_root = tmp_path / "research-sandbox"
    sandbox_root.mkdir()
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(sandbox_root))
    monkeypatch.setenv("RESEARCH_CONTINUATION_STATE_FILE", str(tmp_path / "continuation.json"))


def serve_research_reference_production(
    monkeypatch: pytest.MonkeyPatch,
    check: object,
) -> None:
    """Run the real reference production path, calling ``check(app)`` in place of uvicorn."""

    def _serve(app: FastAPI, **_kwargs: object) -> None:
        check(app)  # type: ignore[operator]

    # The strict launcher refuses a NOT_COMPOSED revision trust admission; the deployment supplies it,
    # so the test supplies an explicit admitting one (same stub the legal and LKW lifecycle tests use).
    original_create = research_main.create_reference_production_process_composition
    monkeypatch.setattr(
        research_main,
        "create_reference_production_process_composition",
        lambda *args, **kwargs: with_admitting_trust_admission(original_create(*args, **kwargs)),
    )
    monkeypatch.setattr(uvicorn, "run", _serve)
    research_main.run_reference_production()
