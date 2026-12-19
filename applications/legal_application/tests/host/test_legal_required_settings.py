# © Artur Czarnecki. All rights reserved.

"""The strict legal host refuses to compose without its operator-provided settings."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from intergrax.applications._shared.memory_provider_admission import MemoryTenantScopeError
from intergrax.distributed.providers.sqlite_kv_store import build_sqlite_distributed_kv_store
from intergrax.fastapi_core.config import ApiEnvironment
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


def _settings(tmp_path: Path) -> LegalBackendSettings:
    return LegalBackendSettings(
        runtime_events_db_path=str(tmp_path / "events.db"),
        environment=ApiEnvironment.DEV,
        legal_default_agent_id="legal",
        legal_llm_provider="ollama",
        enable_rag=True,
        enable_websearch=True,
        observability_otlp_endpoint="http://127.0.0.1:4317",
        host_tenant_id="legal-test-tenant",
    )


@pytest.mark.parametrize(
    ("missing_env", "message"),
    [
        ("INTERGRAX_EMBEDDING_PROVIDER", "INTERGRAX_EMBEDDING_PROVIDER"),
        ("INTERGRAX_INTEGRATION_NOTIFICATION_CHANNEL", "notification_channel"),
    ],
)
def test_strict_legal_host_refuses_to_compose_without_a_required_setting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    missing_env: str,
    message: str,
) -> None:
    install_host_llm_stub(monkeypatch)
    install_diagnostic_cursor_secret(monkeypatch)
    settings = _settings(tmp_path)
    monkeypatch.setattr(
        "legal_application.host.factory.build_legal_manifest",
        lambda _settings_arg=None: build_legal_host_test_manifest(settings),
    )
    projection = build_legal_test_registry_projection(settings)
    monkeypatch.delenv(missing_env)

    with pytest.raises(Exception, match=message):
        create_legal_backend_app(
            registry_projection=projection,
            settings=settings,
            document_store=reference_host_document_store(),
            key_value_cache=build_sqlite_distributed_kv_store(tmp_path / "platform-kv.db"),
        )


def test_strict_legal_host_refuses_to_compose_without_a_host_tenant(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    install_host_llm_stub(monkeypatch)
    install_diagnostic_cursor_secret(monkeypatch)
    settings = replace(_settings(tmp_path), host_tenant_id="")
    monkeypatch.setattr(
        "legal_application.host.factory.build_legal_manifest",
        lambda _settings_arg=None: build_legal_host_test_manifest(settings),
    )

    with pytest.raises(MemoryTenantScopeError, match="require a tenant"):
        create_legal_backend_app(
            registry_projection=build_legal_test_registry_projection(settings),
            settings=settings,
            document_store=reference_host_document_store(),
            key_value_cache=build_sqlite_distributed_kv_store(tmp_path / "platform-kv.db"),
        )
