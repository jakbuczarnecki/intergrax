# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from intergrax.applications.contracts.profile_resolution.errors import EffectiveProfileRevisionError
from intergrax.contracts.execution_continuation_state_store import ExecutionContinuationStateStore
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.fastapi_core.config import ApiEnvironment
from testing_support.host_fixture_wiring import (
    install_diagnostic_cursor_secret,
    install_host_llm_stub,
    reference_host_document_store,
    reference_host_platform_persistence_kwargs,
)

from dispute_sim_application.host.factory import create_dispute_sim_backend_app
from dispute_sim_application.host.settings import DisputeSimBackendSettings
from dispute_sim_application.host.wiring import DisputeSimHostConfigurationError
from dispute_sim_application.tests.dispute_sim_ac3_projection import (
    build_dispute_sim_host_test_manifest,
    build_dispute_sim_test_contract_authority,
    build_dispute_sim_test_registry_projection,
)
from dispute_sim_application.tests.host.conftest import DISPUTE_SIM_TEST_OTLP_ENDPOINT, DISPUTE_SIM_TEST_TENANT_ID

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
def dev_settings() -> DisputeSimBackendSettings:
    return DisputeSimBackendSettings(
        environment=ApiEnvironment.DEV,
        host_tenant_id=DISPUTE_SIM_TEST_TENANT_ID,
        observability_otlp_endpoint=DISPUTE_SIM_TEST_OTLP_ENDPOINT,
        route_prefix="/v1/dispute_sim",
        default_agent_id="dispute_intake",
        identity_source="body_or_context",
        cors_allow_origins=frozenset(),
        allowed_hosts=frozenset(),
        openapi_enabled_override=True,
        api_keys_map={},
    )


@pytest.fixture
def _stub_host_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    install_host_llm_stub(monkeypatch)


@pytest.fixture
def _diagnostic_cursor_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    install_diagnostic_cursor_secret(monkeypatch)


@pytest.fixture
def dispute_sim_host_test_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "dispute_sim_application.host.factory.build_dispute_sim_manifest",
        build_dispute_sim_host_test_manifest,
    )


@pytest.fixture
def _stub_queue_worker_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    from intergrax.applications._shared.queue_worker_wiring import QueueWorkerWiring
    from intergrax.runtime.task.host_task_execution_run_adapter import HostTaskExecutionRunAdapter

    def _wire_optional_queue_execution(*, host_execution, **kwargs: object) -> QueueWorkerWiring:
        del kwargs
        return QueueWorkerWiring(execution_adapter=HostTaskExecutionRunAdapter(host_execution))

    monkeypatch.setattr(
        "dispute_sim_application.host.factory.wire_optional_queue_execution",
        _wire_optional_queue_execution,
    )


def test_dispute_sim_backend_builds_with_queue_worker_disabled(
    runtime_events_db_path: Path,
    execution_continuation_state_store: ExecutionContinuationStateStore,
    dev_settings: DisputeSimBackendSettings,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "dispute_sim_application.host.factory.build_dispute_sim_manifest",
        lambda: build_dispute_sim_host_test_manifest(strict_platform_backing=True),
    )
    app = create_dispute_sim_backend_app(
        registry_projection=build_dispute_sim_test_registry_projection(),
        agent_contract_authority=build_dispute_sim_test_contract_authority(),
        runtime_events_db_path=runtime_events_db_path,
        execution_continuation_state_store=execution_continuation_state_store,
        settings=dev_settings,
        **reference_host_platform_persistence_kwargs(),
    )
    client = TestClient(app)
    assert client.get("/health").status_code in {200, 204}


def test_dispute_sim_backend_builds_with_queue_worker_and_platform_storage(
    runtime_events_db_path: Path,
    execution_continuation_state_store: ExecutionContinuationStateStore,
    dev_settings: DisputeSimBackendSettings,
    dispute_sim_host_test_manifest: None,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    _stub_queue_worker_wiring: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "dispute_sim_application.host.factory.build_dispute_sim_manifest",
        lambda: build_dispute_sim_host_test_manifest(strict_platform_backing=True),
    )
    settings = replace(dev_settings, include_queue_worker=True)
    app = create_dispute_sim_backend_app(
        registry_projection=build_dispute_sim_test_registry_projection(),
        agent_contract_authority=build_dispute_sim_test_contract_authority(),
        runtime_events_db_path=runtime_events_db_path,
        execution_continuation_state_store=execution_continuation_state_store,
        settings=settings,
        **reference_host_platform_persistence_kwargs(),
    )
    client = TestClient(app)
    assert client.get("/health").status_code in {200, 204}


def test_dispute_sim_backend_queue_worker_fails_closed_without_platform_storage(
    runtime_events_db_path: Path,
    execution_continuation_state_store: ExecutionContinuationStateStore,
    dev_settings: DisputeSimBackendSettings,
    dispute_sim_host_test_manifest: None,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = replace(dev_settings, include_queue_worker=True)
    monkeypatch.setattr(
        "dispute_sim_application.host.factory.apply_queue_worker_environment_profile",
        lambda environment: environment,
    )
    with pytest.raises(EffectiveProfileRevisionError, match="durable effective profile revision store"):
        create_dispute_sim_backend_app(
            registry_projection=build_dispute_sim_test_registry_projection(),
            agent_contract_authority=build_dispute_sim_test_contract_authority(),
            runtime_events_db_path=runtime_events_db_path,
            execution_continuation_state_store=execution_continuation_state_store,
            settings=settings,
            document_store=reference_host_document_store(),
        )


def test_dispute_sim_host_exposes_queue_active_work_sources_on_app_state() -> None:
    """WL-K1-A-07: the queue wiring sources reach app.state for the hosted shutdown controller.

    Structural check: the full host build needs STRICT-only observability and notification bindings
    that a unit environment does not provide (the sibling build tests share that precondition).
    """
    import ast
    import inspect

    import dispute_sim_application.host.factory as factory

    tree = ast.parse(inspect.getsource(factory.create_dispute_sim_backend_app))
    sources_from_wiring = any(
        isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "queue_active_work_sources" for t in node.targets)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "active_work_sources"
        for node in ast.walk(tree)
    )
    published_on_state = any(
        isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Attribute) and t.attr == "queue_active_work_sources" for t in node.targets)
        for node in ast.walk(tree)
    )
    assert sources_from_wiring
    assert published_on_state


def test_dispute_sim_strict_host_without_tenant_refuses_to_start(
    runtime_events_db_path: Path,
    execution_continuation_state_store: ExecutionContinuationStateStore,
    dev_settings: DisputeSimBackendSettings,
    dispute_sim_host_test_manifest: None,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
) -> None:
    settings = replace(dev_settings, host_tenant_id="")
    with pytest.raises(DisputeSimHostConfigurationError, match="DISPUTE_SIM_HOST_TENANT_ID"):
        create_dispute_sim_backend_app(
            registry_projection=build_dispute_sim_test_registry_projection(),
            agent_contract_authority=build_dispute_sim_test_contract_authority(),
            runtime_events_db_path=runtime_events_db_path,
            execution_continuation_state_store=execution_continuation_state_store,
            settings=settings,
            **reference_host_platform_persistence_kwargs(),
        )
