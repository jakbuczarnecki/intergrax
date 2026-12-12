# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import hashlib
import hmac
import json
import time

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.sdk._logs.export import LogRecordExportResult

from local_workspace_application.host.factory import create_local_workspace_backend_app
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_test_composition import (
    LKW_TEST_HOST_TENANT_ID,
    lkw_strict_host,  # noqa: F401
    lkw_test_settings,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("lkw_strict_host")]

_PREFIX = "/v1/local_workspace"
_INTAKE_PREFIX = "/v1/interactions"


_SIGNING_SECRET = "unit-test-inbound-signing-secret"


@pytest.fixture(autouse=True)
def _signed_inbound_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    """A strict host forbids unverified intake, so every intake request here is signed."""
    # A signed webhook carries no harness credential; its tenant comes from deployment config.
    monkeypatch.setenv("INTERGRAX_HARNESS_TENANT_ID", LKW_TEST_HOST_TENANT_ID)
    monkeypatch.setenv("INTERGRAX_INBOUND_VERIFIER", "slack")
    monkeypatch.setenv("INTERGRAX_SLACK_SIGNING_SECRET", _SIGNING_SECRET)
    monkeypatch.setenv("INTERGRAX_SLACK_VERIFY_SIGNATURE", "true")
    # No collector runs in unit tests, and a failed export of a critical event fails the run.
    monkeypatch.setattr(OTLPLogExporter, "export", lambda _self, _batch: LogRecordExportResult.SUCCESS)


def _post_signed(client: TestClient, url: str, payload: dict[str, object]) -> Response:
    body = json.dumps(payload)
    timestamp = str(int(time.time()))
    digest = hmac.new(_SIGNING_SECRET.encode(), f"v0:{timestamp}:{body}".encode(), hashlib.sha256).hexdigest()
    return client.post(
        url,
        content=body,
        headers={
            "Content-Type": "application/json",
            "X-Slack-Request-Timestamp": timestamp,
            "X-Slack-Signature": f"v0={digest}",
        },
    )


def _settings_with_interactions() -> LocalWorkspaceBackendSettings:
    return lkw_test_settings(
        include_interaction_routes=True,
        include_mcp=False,
        include_scheduler=False,
        interaction_surface="lab_json",
        interaction_execute_default=True,
    )


def test_run_and_interaction_intake_share_task_executor() -> None:
    settings = _settings_with_interactions()
    app = create_local_workspace_backend_app(
        registry_projection=build_lkw_test_registry_projection(settings), settings=settings
    )
    shared_executor = app.state.lkw_task_executor
    with TestClient(app) as client:
        run_response = client.post(
            f"{_PREFIX}/run",
            json={"tenant_id": LKW_TEST_HOST_TENANT_ID, "message": "hello", "capability": "local.workspace.search"},
        )
        intake_response = _post_signed(
            client,
            f"{_INTAKE_PREFIX}/intake?execute=true&tenant={LKW_TEST_HOST_TENANT_ID}",
            {
                "message": "hello",
                "capability": "local.workspace.search",
                "user_id": "u1",
            },
        )
    assert run_response.status_code == 200
    assert intake_response.status_code == 200
    assert app.state.lkw_task_executor is shared_executor


def test_interaction_metadata_survives_execution() -> None:
    settings = _settings_with_interactions()
    app = create_local_workspace_backend_app(
        registry_projection=build_lkw_test_registry_projection(settings), settings=settings
    )
    with TestClient(app) as client:
        response = _post_signed(
            client,
            f"{_INTAKE_PREFIX}/intake?execute=false&tenant={LKW_TEST_HOST_TENANT_ID}",
            {
                "message": "hello",
                "capability": "local.workspace.search",
                "user_id": "u1",
                "metadata": {"proof_marker": "lkw-6a"},
            },
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["capability"] == "local.workspace.search"
    assert body["interaction_channel"] == "lab"


def test_run_and_intake_reject_work_when_not_ready() -> None:
    settings = _settings_with_interactions()
    app = create_local_workspace_backend_app(
        registry_projection=build_lkw_test_registry_projection(settings), settings=settings
    )
    lifecycle = app.state.lkw_host_lifecycle
    with TestClient(app) as client:
        lifecycle.transition_to_stopping()
        run_response = client.post(
            f"{_PREFIX}/run",
            json={"tenant_id": LKW_TEST_HOST_TENANT_ID, "message": "hello", "capability": "local.workspace.search"},
        )
        intake_response = _post_signed(
            client,
            f"{_INTAKE_PREFIX}/intake?execute=true&tenant={LKW_TEST_HOST_TENANT_ID}",
            {
                "message": "hello",
                "capability": "local.workspace.search",
                "user_id": "u1",
            },
        )
    assert run_response.status_code == 503
    assert run_response.json()["detail"]["error_id"] == "lkw_host_stopping"
    assert intake_response.status_code == 503
    assert intake_response.json()["detail"]["error_id"] == "lkw_host_stopping"
