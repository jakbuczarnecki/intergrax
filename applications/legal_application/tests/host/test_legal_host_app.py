# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.fastapi_core.auth.api_key import ApiKeyIdentity
from intergrax.fastapi_core.config import ApiEnvironment
from intergrax.integrations.providers.relational_store.sqlite.config import ENV_SQLITE_DATA_DIR
from intergrax.integrations.providers.relational_store.sqlite.paths import (
    ENV_HUMAN_DECISIONS_DB,
    HUMAN_DECISIONS_DB_NAME,
)
from intergrax.runtime.human.store import SQLiteHumanDecisionStore
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from testing_support.host_fixture_wiring import (
    install_diagnostic_cursor_secret,
    install_host_llm_stub,
)

from legal_application.host.main import create_legal_process_app
from legal_application.host.settings import LegalBackendSettings
from legal_application.tests.legal_reference_lifecycle import activated_legal_composition

pytestmark = pytest.mark.unit


def test_settings_prod_requires_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEGAL_BACKEND_ENV", "prod")
    monkeypatch.delenv("LEGAL_BACKEND_BOOTSTRAP_API_KEY", raising=False)
    monkeypatch.delenv("LEGAL_BACKEND_API_KEYS_JSON", raising=False)
    monkeypatch.delenv("LEGAL_BACKEND_ALLOW_UNAUTHENTICATED", raising=False)
    with pytest.raises(ValueError, match="Production Legal backend requires"):
        LegalBackendSettings.from_env()


@pytest.fixture
def dev_settings(tmp_path: Path) -> LegalBackendSettings:
    return LegalBackendSettings(
        runtime_events_db_path=str(tmp_path / "events.db"),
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
        # The STRICT host takes identity from the request context only.
        api_keys_map={
            "gate-test-harness-key": ApiKeyIdentity(tenant_id="legal-test-tenant", user_id="user-host", scopes=())
        },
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
def legal_app(
    dev_settings: LegalBackendSettings,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    tmp_path: Path,
) -> Iterator[FastAPI]:
    """The shipped STRICT host on a deployed and activated reference revision."""
    with activated_legal_composition(dev_settings, tmp_path) as (composition, _):
        yield create_legal_process_app(process_composition=composition, settings=dev_settings)


def test_legal_backend_exposes_health_and_openapi(
    legal_app: FastAPI,
) -> None:
    app = legal_app
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code in {200, 204}, r.text
    o = client.get("/openapi.json")
    assert o.status_code == 200
    assert "Legal" in app.title or "legal" in app.title.lower()


@pytest.mark.gate
def test_legal_backend_chat_with_host_execution(
    legal_app: FastAPI,
    product_harness_api_key: str,
    harness_auth_headers: dict[str, str],
) -> None:
    from intergrax.runtime.task.task import TaskResult, TaskState

    client = TestClient(legal_app, headers=harness_auth_headers)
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
                "tenant_id": "legal-test-tenant",
                "user_id": "user-host",
            },
        )
    assert r.status_code == 200, r.text
    assert r.json()["answer"] == "nexus host ok"
    run_mock.assert_awaited_once()


class _HostRuntimeRequested(RuntimeError):
    """Abort the host factory at the runtime boundary, after recording what it hands over."""


def test_legal_host_hands_runtime_durable_human_decision_store(
    dev_settings: LegalBackendSettings,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """AFS-W7-05-P192: the shipped STRICT host, durable root under tmp_path."""
    monkeypatch.setenv(ENV_SQLITE_DATA_DIR, str(tmp_path))
    monkeypatch.delenv(ENV_HUMAN_DECISIONS_DB, raising=False)
    with activated_legal_composition(dev_settings, tmp_path) as (composition, _):
        captured: dict[str, object] = {}

        def _record(*_args: object, **kwargs: object) -> None:
            captured.update(kwargs)
            raise _HostRuntimeRequested()

        with patch(
            "legal_application.host.factory.build_harness_host_runtime",
            side_effect=_record,
        ):
            with pytest.raises(_HostRuntimeRequested):
                create_legal_process_app(process_composition=composition, settings=dev_settings)

        assert "disable_human_decision_persistence" not in captured
        assert isinstance(captured.get("human_decision_store"), SQLiteHumanDecisionStore)
        assert (tmp_path / HUMAN_DECISIONS_DB_NAME).is_file()
