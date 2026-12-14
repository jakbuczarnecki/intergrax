# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime, build_harness_host_runtime
from intergrax.applications._shared.host_queue_execution_wiring import (
    apply_queue_worker_integration_profile,
    resolve_host_queue_execution_dependencies,
)
from intergrax.applications._shared.production_platform_persistence import (
    resolve_reference_production_strict_host_environment,
)
from intergrax.distributed.contracts.kv_store import (
    DistributedKVStore,
    DistributedKVStoreProvider,
)
from intergrax.distributed.providers.sqlite_kv_store import build_sqlite_distributed_kv_store
from intergrax.integrations.registry.profile import IntegrationProfile
from testing_support.host_fixture_wiring import (
    install_diagnostic_cursor_secret,
    install_host_llm_stub,
)
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)
from tests.unit.queueing.worker.dispatcher_test_kv import DispatcherTestKVStore

from legal_application.host.orchestration_decision_requirement_policy import (
    resolve_legal_harness_orchestration_decision_requirement_policy,
)
from legal_application.host.settings import LegalBackendSettings
from legal_application.host.wiring import build_legal_manifest, declare_legal_tool_admission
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


def _legal_strict_operator_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Operator-required settings of the strict legal host, with explicit test values."""
    install_host_llm_stub(monkeypatch)
    install_diagnostic_cursor_secret(monkeypatch)
    for name, value in (
        ("INTERGRAX_HARNESS_API_KEY", "gate-test-harness-key"),
        ("INTERGRAX_EMBEDDING_PROVIDER", "ollama"),
        ("INTERGRAX_QDRANT_TENANT_ID", "legal-test-tenant"),
        ("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox")),
        ("INTERGRAX_INTEGRATION_NOTIFICATION_CHANNEL", "log"),
        ("LEGAL_HOST_TENANT_ID", "legal-test-tenant"),
        ("LEGAL_OBSERVABILITY_OTLP_ENDPOINT", "http://127.0.0.1:4317"),
        ("LEGAL_ENABLE_RAG", "true"),
        ("LEGAL_ENABLE_WEBSEARCH", "true"),
    ):
        monkeypatch.setenv(name, value)


@pytest.fixture
def strict_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[HarnessHostRuntime]:
    """STRICT legal harness runtime on a deployed revision with restart-durable platform stores."""
    _legal_strict_operator_settings(monkeypatch, tmp_path)
    settings = LegalBackendSettings.from_env()
    manifest = build_legal_manifest(settings)
    with activated_legal_composition(settings, tmp_path) as (composition, projection):
        env = resolve_reference_production_strict_host_environment(declare_legal_tool_admission(manifest.environment))
        authority = composition.agent_platform_runtime.registry_projection_authority
        yield build_harness_host_runtime(
            manifest.model_copy(update={"environment": env}),
            env,
            settings=settings,
            registry_projection=projection,
            document_store=ProcessRestartQualificationDocumentStore(),
            key_value_cache=build_sqlite_distributed_kv_store(tmp_path / "platform-kv.db"),
            runtime_events_db_path=tmp_path / "events.db",
            orchestration_decision_requirement_policy=resolve_legal_harness_orchestration_decision_requirement_policy(
                None
            ),
            memory_admission_evidence=composition.memory_admission_evidence,
            agent_contract_authority=authority.roster_contract_authority_for(
                resolved=authority.require_for_revision(
                    application_id=manifest.app_id,
                    application_environment_id=env.profile_id,
                    runtime_revision_id=projection.evidence.runtime_revision_id,
                ),
                manifest=manifest,
            ),
            execution_continuation_state_store=composition.execution_continuation_state_store,
            tenant_id=settings.host_tenant_id,
            disable_human_decision_persistence=True,
        )


def _with_key_value_cache(runtime: HarnessHostRuntime, key_value_cache: object) -> HarnessHostRuntime:
    """The same runtime with another key_value_cache capability in its tool wiring context."""
    composition = runtime.env_wiring.composition
    context = replace(composition.tool_wiring_context, key_value_cache=key_value_cache)
    return replace(
        runtime,
        env_wiring=replace(runtime.env_wiring, composition=replace(composition, tool_wiring_context=context)),
    )


def test_apply_queue_worker_integration_profile_adds_platform_bindings() -> None:
    profile = IntegrationProfile.legal_product()
    enriched = apply_queue_worker_integration_profile(profile)
    assert enriched.key_value_cache is not None
    assert enriched.document_store is not None


def test_resolve_host_queue_execution_dependencies_requires_platform_storage(
    strict_runtime: HarnessHostRuntime,
) -> None:
    with pytest.raises(ValueError, match="key_value_cache"):
        resolve_host_queue_execution_dependencies(_with_key_value_cache(strict_runtime, None))


def test_resolve_host_queue_execution_dependencies_accepts_direct_distributed_kv_store(
    strict_runtime: HarnessHostRuntime,
) -> None:
    deps = resolve_host_queue_execution_dependencies(
        _with_key_value_cache(strict_runtime, DispatcherTestKVStore()),
    )
    assert isinstance(deps.kv_store, DistributedKVStore)


def test_resolve_host_queue_execution_dependencies_accepts_distributed_kv_store_provider(
    strict_runtime: HarnessHostRuntime,
) -> None:
    deps = resolve_host_queue_execution_dependencies(
        _with_key_value_cache(strict_runtime, _QueueWorkerKeyValueCache(kv_store=DispatcherTestKVStore())),
    )
    assert isinstance(deps.kv_store, DistributedKVStore)


def test_resolve_host_queue_execution_dependencies_rejects_provider_with_non_kv_store(
    strict_runtime: HarnessHostRuntime,
) -> None:
    class _AccidentalKvAttr:
        kv_store = object()

    with pytest.raises(ValueError, match="DistributedKVStore via kv_store"):
        resolve_host_queue_execution_dependencies(_with_key_value_cache(strict_runtime, _AccidentalKvAttr()))


def test_resolve_host_queue_execution_dependencies_rejects_unrelated_capability(
    strict_runtime: HarnessHostRuntime,
) -> None:
    class _UnrelatedCapability:
        pass

    with pytest.raises(ValueError, match="DistributedKVStoreProvider"):
        resolve_host_queue_execution_dependencies(_with_key_value_cache(strict_runtime, _UnrelatedCapability()))


def test_distributed_kv_store_provider_structural_typing_accepts_kv_store_surface() -> None:
    """Runtime-checkable protocol is structural: any object exposing kv_store matches."""
    kv = DispatcherTestKVStore()

    class _KvOnlySurface:
        @property
        def kv_store(self) -> DistributedKVStore:
            return kv

    assert isinstance(_KvOnlySurface(), DistributedKVStoreProvider)


def test_resolve_host_queue_execution_dependencies_wires_platform_storage(
    strict_runtime: HarnessHostRuntime,
) -> None:
    deps = resolve_host_queue_execution_dependencies(strict_runtime)
    assert isinstance(deps.kv_store, DistributedKVStore)
    assert deps.causal_evidence_persistence is not None
