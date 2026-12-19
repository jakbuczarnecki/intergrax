# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from intergrax.applications._shared.production_platform_persistence import ProductionPlatformPersistence
from intergrax.applications.contracts.profile_resolution.errors import EffectiveProfileRevisionError
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.distributed.providers.sqlite_kv_store import build_sqlite_distributed_kv_store
from intergrax.fastapi_core.config import ApiEnvironment
from testing_support.host_fixture_wiring import (
    install_diagnostic_cursor_secret,
    install_host_llm_stub,
    reference_host_document_store,
)
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)

from legal_application.host.factory import create_legal_backend_app
from legal_application.host.main import create_legal_process_app
from legal_application.host.settings import LegalBackendSettings
from legal_application.tests.legal_reference_lifecycle import activated_legal_composition

pytestmark = pytest.mark.unit


@dataclass
class _QueueWorkerKeyValueCache:
    kv_store: DistributedKVStore

    def get(self, tenant_id: str, key: str) -> bytes | None:
        return self.kv_store.get(tenant_id, key)

    def set(
        self,
        tenant_id: str,
        key: str,
        value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> None:
        self.kv_store.set(tenant_id, key, value, ttl_seconds=ttl_seconds)

    def delete(self, tenant_id: str, key: str) -> None:
        self.kv_store.delete(tenant_id, key)

    def set_if_absent(
        self,
        tenant_id: str,
        key: str,
        value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        return self.kv_store.compare_and_set(
            tenant_id,
            key,
            None,
            value,
            ttl_seconds=ttl_seconds,
        )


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
def _stub_queue_worker_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    from intergrax.applications._shared.queue_worker_wiring import QueueWorkerWiring
    from intergrax.runtime.task.host_task_execution_run_adapter import HostTaskExecutionRunAdapter

    def _wire_optional_queue_execution(*, host_execution, **kwargs: object) -> QueueWorkerWiring:
        del kwargs
        return QueueWorkerWiring(execution_adapter=HostTaskExecutionRunAdapter(host_execution))

    monkeypatch.setattr(
        "legal_application.host.factory.wire_optional_queue_execution",
        _wire_optional_queue_execution,
    )


def test_legal_backend_builds_with_queue_worker_disabled(
    dev_settings: LegalBackendSettings,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    tmp_path: Path,
) -> None:
    with activated_legal_composition(dev_settings, tmp_path) as (composition, _):
        app = create_legal_process_app(process_composition=composition, settings=dev_settings)
        client = TestClient(app)
        assert client.get("/health").status_code in {200, 204}


def test_legal_backend_builds_with_queue_worker_and_platform_storage(
    dev_settings: LegalBackendSettings,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    _stub_queue_worker_wiring: None,
    tmp_path: Path,
) -> None:
    settings = replace(
        dev_settings,
        include_queue_worker=True,
        artifact_retention_tenant_ids=("legal-test-tenant",),
        artifact_store_sqlite_path=str(tmp_path / "artifacts.db"),
    )
    with activated_legal_composition(settings, tmp_path) as (composition, projection):
        app = create_legal_backend_app(
            registry_projection=projection,
            process_composition=composition,
            settings=settings,
            document_store=reference_host_document_store(),
            key_value_cache=build_sqlite_distributed_kv_store(tmp_path / "platform-kv.db"),
        )
        client = TestClient(app)
        assert client.get("/health").status_code in {200, 204}


def test_legal_backend_queue_worker_fails_closed_without_platform_storage(
    dev_settings: LegalBackendSettings,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    tmp_path: Path,
) -> None:
    settings = replace(dev_settings, include_queue_worker=True)
    with activated_legal_composition(settings, tmp_path) as (composition, _):
        with pytest.raises(EffectiveProfileRevisionError, match="durable effective profile revision store"):
            create_legal_process_app(process_composition=composition, settings=settings)


def test_legal_queue_worker_composes_on_durable_shared_persistence_bound_by_the_root(
    dev_settings: LegalBackendSettings,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    _stub_queue_worker_wiring: None,
    tmp_path: Path,
) -> None:
    settings = replace(
        dev_settings,
        include_queue_worker=True,
        artifact_retention_tenant_ids=("legal-test-tenant",),
        artifact_store_sqlite_path=str(tmp_path / "artifacts.db"),
    )
    shared = ProductionPlatformPersistence(
        kv_store=build_sqlite_distributed_kv_store(tmp_path / "shared-kv.db"),
        document_store=ProcessRestartQualificationDocumentStore(),
        db_path=tmp_path / "shared-kv.db",
    )
    with activated_legal_composition(settings, tmp_path, platform_persistence=shared) as (composition, _):
        app = create_legal_process_app(process_composition=composition, settings=settings)
        assert TestClient(app).get("/health").status_code in {200, 204}
