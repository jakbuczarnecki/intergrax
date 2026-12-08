# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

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
