# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from intergrax.fastapi_core.config import ApiEnvironment
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from testing_support.host_fixture_wiring import (
    install_diagnostic_cursor_secret,
    install_host_llm_stub,
    reference_host_document_store,
)

from legal_application.host.factory import create_legal_backend_app
from legal_application.host.settings import LegalBackendSettings
from legal_application.tests.legal_ac3_projection import (
    build_legal_host_test_manifest,
    build_legal_test_registry_projection,
)

pytestmark = pytest.mark.unit


def test_settings_prod_requires_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEGAL_BACKEND_ENV", "prod")
    monkeypatch.delenv("LEGAL_BACKEND_BOOTSTRAP_API_KEY", raising=False)
    monkeypatch.delenv("LEGAL_BACKEND_API_KEYS_JSON", raising=False)
    monkeypatch.delenv("LEGAL_BACKEND_ALLOW_UNAUTHENTICATED", raising=False)
    with pytest.raises(ValueError, match="Production Legal backend requires"):
        LegalBackendSettings.from_env()


@pytest.fixture
def dev_settings() -> LegalBackendSettings:
    return LegalBackendSettings(
        observability_otlp_endpoint="http://127.0.0.1:4317",
        host_tenant_id="legal-test-tenant",
        environment=ApiEnvironment.DEV,
        legal_product_profile="strict_legal",
        legal_llm_provider="ollama",
        legal_default_agent_id="legal",
        route_prefix="/v1/legal",
        identity_source="body_or_context",
        cors_allow_origins=frozenset(),
        allowed_hosts=frozenset(),
        openapi_enabled_override=True,
        session_sqlite_path=None,
        api_keys_map={},
        enable_rag=True,
        enable_websearch=True,
    )


@pytest.fixture
def _stub_host_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    install_host_llm_stub(monkeypatch)


@pytest.fixture
def _diagnostic_cursor_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    install_diagnostic_cursor_secret(monkeypatch)


@pytest.fixture
def legal_host_test_manifest(monkeypatch: pytest.MonkeyPatch, dev_settings: LegalBackendSettings) -> None:
    monkeypatch.setattr(
        "legal_application.host.factory.build_legal_manifest",
        lambda settings=None: build_legal_host_test_manifest(settings or dev_settings),
    )


def test_legal_backend_exposes_health_and_openapi(
    dev_settings: LegalBackendSettings,
    legal_host_test_manifest: None,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
) -> None:
    app = create_legal_backend_app(
        registry_projection=build_legal_test_registry_projection(dev_settings),
        settings=dev_settings,
        document_store=reference_host_document_store(),
    )
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code in {200, 204}, r.text
    o = client.get("/openapi.json")
    assert o.status_code == 200
    assert "Legal" in app.title or "legal" in app.title.lower()


@pytest.mark.gate
def test_legal_backend_chat_with_host_execution(
    dev_settings: LegalBackendSettings,
    legal_host_test_manifest: None,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    product_harness_api_key: str,
    harness_auth_headers: dict[str, str],
) -> None:
    from intergrax.runtime.task.task import TaskResult, TaskState

    app = create_legal_backend_app(
        registry_projection=build_legal_test_registry_projection(dev_settings),
        settings=dev_settings,
        document_store=reference_host_document_store(),
    )
    client = TestClient(app, headers=harness_auth_headers)
    task_result = TaskResult(
        authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        task_id="run-nexus-host",
        run_id="run-nexus-host",
        state=TaskState.COMPLETED,
        answer="nexus host ok",
    )
    with patch(
        "intergrax.runtime.execution.host_task.HostTaskExecution.execute",
        new_callable=AsyncMock,
        return_value=task_result,
    ) as run_mock:
        r = client.post(
            "/v1/legal/chat",
            json={
                "message": "ping",
                "session_id": "s-host",
                "tenant_id": "ten-host",
                "user_id": "user-host",
            },
        )
    assert r.status_code == 200, r.text
    assert r.json()["answer"] == "nexus host ok"
    run_mock.assert_awaited_once()
