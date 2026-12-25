# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.integrations.providers.relational_store.sqlite.config import ENV_SQLITE_DATA_DIR
from intergrax.integrations.providers.relational_store.sqlite.paths import (
    ENV_HUMAN_DECISIONS_DB,
    HUMAN_DECISIONS_DB_NAME,
)
from intergrax.runtime.human.store import SQLiteHumanDecisionStore

from research_application.tests.research_strict_host_support import (
    install_research_strict_environment,
    serve_research_reference_production,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def test_research_application_composes_strict_and_serves_health(
    configured_research_llm: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    install_research_strict_environment(monkeypatch, tmp_path)
    statuses: list[int] = []

    def _check(app: FastAPI) -> None:
        with TestClient(app) as client:
            statuses.append(client.get("/health").status_code)

    serve_research_reference_production(monkeypatch, _check)

    assert statuses == [200]


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ("RESEARCH_HOST_TENANT_ID", "require a tenant"),
        ("RESEARCH_OBSERVABILITY_OTLP_ENDPOINT", "otlp_export_endpoint"),
        ("INTERGRAX_SANDBOX_ROOT", "explicit sandbox root"),
        ("RESEARCH_CONTINUATION_STATE_FILE", "RESEARCH_CONTINUATION_STATE_FILE"),
    ],
)
def test_research_strict_composition_fails_closed_without_required_setting(
    configured_research_llm: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    missing: str,
    message: str,
) -> None:
    install_research_strict_environment(monkeypatch, tmp_path)
    monkeypatch.delenv(missing)
    served: list[FastAPI] = []

    with pytest.raises(Exception, match=message):
        serve_research_reference_production(monkeypatch, served.append)

    assert served == []


class _HostRuntimeRequested(RuntimeError):
    """Abort the host factory at the runtime boundary, after recording what it hands over."""


def test_research_host_hands_runtime_durable_human_decision_store(
    configured_research_llm: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """AFS-W7-05-P192: reference production path, durable root under tmp_path."""
    install_research_strict_environment(monkeypatch, tmp_path)
    monkeypatch.setenv(ENV_SQLITE_DATA_DIR, str(tmp_path))
    monkeypatch.delenv(ENV_HUMAN_DECISIONS_DB, raising=False)
    captured: dict[str, object] = {}

    def _record(*_args: object, **kwargs: object) -> None:
        captured.update(kwargs)
        raise _HostRuntimeRequested()

    with patch(
        "research_application.host.factory.build_harness_host_runtime",
        side_effect=_record,
    ):
        with pytest.raises(_HostRuntimeRequested):
            serve_research_reference_production(monkeypatch, lambda _app: None)

    assert "disable_human_decision_persistence" not in captured
    assert isinstance(captured.get("human_decision_store"), SQLiteHumanDecisionStore)
    assert (tmp_path / HUMAN_DECISIONS_DB_NAME).is_file()
