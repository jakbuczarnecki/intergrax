# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from intergrax.fastapi_core.config import ApiEnvironment
from intergrax.integrations.providers.relational_store.sqlite.config import ENV_SQLITE_DATA_DIR
from intergrax.integrations.providers.relational_store.sqlite.paths import (
    ENV_HUMAN_DECISIONS_DB,
    HUMAN_DECISIONS_DB_NAME,
)
from intergrax.runtime.human.store import SQLiteHumanDecisionStore

from lab_application.host.factory import create_lab_application
from lab_application.host.settings import LabApplicationSettings

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def test_lab_application_lists_agents() -> None:
    client = TestClient(create_lab_application(settings=LabApplicationSettings(environment=ApiEnvironment.DEV)))
    response = client.get("/v1/lab/agents")
    assert response.status_code == 200
    assert response.json()["agents"]


class _HostRuntimeRequested(RuntimeError):
    """Abort the host factory at the runtime boundary, after recording what it hands over."""


def test_lab_host_hands_runtime_durable_human_decision_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """AFS-W7-05-P192: production environment settings, durable root under tmp_path."""
    monkeypatch.setenv(ENV_SQLITE_DATA_DIR, str(tmp_path))
    monkeypatch.delenv(ENV_HUMAN_DECISIONS_DB, raising=False)
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "synthetic-lab-test-key")
    settings = LabApplicationSettings(environment=ApiEnvironment.PROD, secrets_backend_slug="vault")
    captured: dict[str, object] = {}

    def _record(*_args: object, **kwargs: object) -> None:
        captured.update(kwargs)
        raise _HostRuntimeRequested()

    with patch(
        "lab_application.host.factory.build_harness_host_runtime",
        side_effect=_record,
    ):
        with pytest.raises(_HostRuntimeRequested):
            create_lab_application(settings=settings)

    assert "disable_human_decision_persistence" not in captured
    assert isinstance(captured.get("human_decision_store"), SQLiteHumanDecisionStore)
    assert (tmp_path / HUMAN_DECISIONS_DB_NAME).is_file()
