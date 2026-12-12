# © Artur Czarnecki. All rights reserved.

"""The shared debug app of a fail-closed harness host applies the host identity profile (KR-36)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from intergrax.applications._shared import identity_wiring
from intergrax.applications._shared.harness_host_auxiliary_wiring import create_harness_host_debug_app
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.runtime.registry.agent_registry import AgentRegistry

pytestmark = pytest.mark.unit


def _debug_client(env: ApplicationEnvironmentProfile, tmp_path: Path) -> TestClient:
    runtime = SimpleNamespace(
        environment=env,
        execution=MagicMock(),
        observability=SimpleNamespace(
            trace_db_path=tmp_path / "trace.db",
            runtime_events_db_path=tmp_path / "events.db",
            trace_store=None,
            runtime_event_store=None,
        ),
    )
    app = create_harness_host_debug_app(
        runtime,  # type: ignore[arg-type]
        registry=AgentRegistry(),
        experiments_db_path=tmp_path / "experiments.db",
        checkpoints_db_path=tmp_path / "checkpoints.db",
    )
    return TestClient(app, raise_server_exceptions=False)


def test_strict_debug_app_refuses_anonymous_caller_with_identity_provider_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("INTERGRAX_HARNESS_API_KEY", raising=False)
    monkeypatch.setattr(identity_wiring, "resolve_identity_provider_backend", lambda _profile: MagicMock())
    client = _debug_client(ApplicationEnvironmentProfile.product_defaults(), tmp_path)

    response = client.get("/debug/experiments")

    assert response.status_code == 401, response.text
