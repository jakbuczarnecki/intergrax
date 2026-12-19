# © Artur Czarnecki. All rights reserved.

"""Shared LKW test composition built from the platform wiring functions."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from secrets import token_bytes, token_hex
from typing import Any
from uuid import uuid4

import pytest
from fastapi import FastAPI
from intergrax.applications._shared import harness_host_runtime
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime
from intergrax.applications._shared.production_execution_continuation_store import (
    initialize_production_execution_continuation_state_file,
)
from intergrax.applications._shared.roster_agent_contract_authority import (
    materialize_manifest_contract_authority_lab_compat,
)
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.contracts.credential import CredentialResolutionMode
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.integrations.contracts.vector_store import VectorStore
from intergrax.integrations.providers.vector_store.inmemory.bundle import create_inmemory_vector_store
from intergrax.integrations.providers.vector_store.qdrant import opens as qdrant_opens
from intergrax.integrations.providers.vector_store.qdrant.config import QdrantIntegrationConfig
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
from intergrax.queueing.providers.document_store.colocated_worker import DocumentStoreTaskWorker
from intergrax.queueing.worker.registry import TaskExecutionRegistry
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.observability.document_store_causal_evidence_persistence import (
    wire_causal_evidence_persistence,
)
from intergrax.skills import skill_execution_pinning_wiring as skill_pinning
from intergrax.skills.execution_pinning_persistence import DocumentStoreSkillExecutionPinningStore
from testing_support.composed_trust_admission_stub import with_admitting_trust_admission
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore
from testing_support.mcp_ac3_strict_product_memory_test_wiring import (
    apply_strict_product_memory_test_patches,
)

from local_workspace_application.host import background_worker_main, continuation_state, host_runtime_composition
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.serving.tenant_authority import (
    LkwTenantAuthority,
    bind_lkw_tenant_authority,
)

LKW_TEST_HOST_TENANT_ID = "lkw-test-tenant"
_LKW_TEST_SANDBOX_ROOT = Path(".tmp/session/lkw-tests/sandbox")
_LKW_TEST_PINNING_ROOT = Path(".tmp/session/lkw-tests/skill-pins")
_LKW_TEST_CONTINUATION_ROOT = Path(".tmp/session/lkw-tests/continuation")
_LKW_TEST_OTLP_ENDPOINT = "http://127.0.0.1:0/v1/logs"


def build_lkw_test_task_worker(
    queue: DocumentStoreTaskQueue,
    registry: TaskExecutionRegistry,
    *,
    document_store: DocumentStore,
) -> DocumentStoreTaskWorker:
    """Durable worker composed with the same authorities as the LKW sync runtime."""
    admission = wire_background_execution_admission_dependencies(document_store=document_store)
    return DocumentStoreTaskWorker(
        queue,
        registry,
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=document_store),
    )


def _open_in_process_rag_store(
    config: QdrantIntegrationConfig,
    **_kwargs: object,
) -> VectorStore:
    store = create_inmemory_vector_store(tenant_id=config.require_tenant_id())
    assert isinstance(store, VectorStore)
    return store


def lkw_test_settings(**values: object) -> LocalWorkspaceBackendSettings:
    """Explicit settings carrying the OTLP endpoint and host tenant the strict profile requires."""
    values.setdefault("host_tenant_id", LKW_TEST_HOST_TENANT_ID)
    values.setdefault("observability_otlp_endpoint", _LKW_TEST_OTLP_ENDPOINT)
    return LocalWorkspaceBackendSettings(**values)  # type: ignore[arg-type]


def _use_manifest_contract_authority(monkeypatch: pytest.MonkeyPatch) -> None:
    """Supply roster contract authority from the manifest for unit-test hosts.

    The LKW host composition does not yet pass a revision-bound authority itself.
    """
    original = harness_host_runtime.wire_application_environment

    def _wire(manifest: ApplicationManifest, *args: object, **kwargs: object) -> object:
        if kwargs.get("agent_contract_authority") is None:
            kwargs["agent_contract_authority"] = materialize_manifest_contract_authority_lab_compat(manifest)
        return original(manifest, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(harness_host_runtime, "wire_application_environment", _wire)


def _use_durable_skill_pinning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Back skill execution pins with a file store when the test injects a volatile one.

    The production durability guard still runs against a store that survives process restart.
    """
    resolve = skill_pinning.resolve_skill_execution_pinning_wiring
    root = _LKW_TEST_PINNING_ROOT.resolve()
    root.mkdir(parents=True, exist_ok=True)
    backing = SqliteFileDocumentStore(root / f"{uuid4().hex}.sqlite", cursor_secret=token_bytes(32))
    store = DocumentStoreSkillExecutionPinningStore(backing)

    def _resolve(**kwargs: Any) -> Any:
        if kwargs.get("kv_store") is None and kwargs.get("pinning_store") is None:
            kwargs["pinning_store"] = store
        return resolve(**kwargs)

    monkeypatch.setattr(skill_pinning, "resolve_skill_execution_pinning_wiring", _resolve)


def _use_durable_runtime_document_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve the host runtime document store to a file-backed store.

    The product resolves MongoDB when its URI is configured; unit tests have no server, and strict
    composition refuses a volatile store for the effective profile revision and pinning authorities.
    """
    monkeypatch.setattr(
        host_runtime_composition, "resolve_lkw_runtime_document_store", durable_runtime_document_store_resolver()
    )


def durable_runtime_document_store_resolver() -> Callable[..., DocumentStore]:
    """Return a resolver that yields a new file-backed store per call (reuse hook for other composers)."""
    root = _LKW_TEST_PINNING_ROOT.resolve()

    def _resolve(settings: object = None) -> DocumentStore:
        root.mkdir(parents=True, exist_ok=True)
        return SqliteFileDocumentStore(root / f"runtime-{uuid4().hex}.sqlite", cursor_secret=token_bytes(32))

    return _resolve


_BUILT_HOST_RUNTIMES: list[HarnessHostRuntime] = []


def close_lkw_test_host_runtimes() -> None:
    """Stop the non-daemon admission threads of hosts a test built without running their lifespan."""
    while _BUILT_HOST_RUNTIMES:
        _BUILT_HOST_RUNTIMES.pop().close()


def _track_host_runtimes(monkeypatch: pytest.MonkeyPatch) -> None:
    build = host_runtime_composition.build_harness_host_runtime

    def _build(*args: Any, **kwargs: Any) -> HarnessHostRuntime:
        runtime = build(*args, **kwargs)
        _BUILT_HOST_RUNTIMES.append(runtime)
        return runtime

    monkeypatch.setattr(host_runtime_composition, "build_harness_host_runtime", _build)


def _use_per_host_continuation_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every composed test host its own initialized durable continuation file."""
    root = _LKW_TEST_CONTINUATION_ROOT.resolve()

    def _resolve(settings: object, role: object) -> Path:
        path = root / f"{uuid4().hex}.json"
        initialize_production_execution_continuation_state_file(path)
        return path

    monkeypatch.setattr(continuation_state, "resolve_local_workspace_continuation_state_file", _resolve)


def use_lkw_strict_composition(monkeypatch: pytest.MonkeyPatch) -> None:
    """Admissible settings for the strict LKW product profile in unit tests.

    Strict admission still runs: the STABLE ``qdrant`` catalog entry opens an in-process store
    instead of a server, OTLP export gets a loopback endpoint, and memory providers are admitted
    on qualification-runner evidence. Roster contract authority comes from the manifest.
    """
    monkeypatch.setenv("LOCAL_WORKSPACE_VECTOR_STORE", "qdrant")
    monkeypatch.setenv("INTERGRAX_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET", token_hex(32))
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(_LKW_TEST_SANDBOX_ROOT.resolve()))
    monkeypatch.setattr(qdrant_opens, "_open_rag_store", _open_in_process_rag_store)
    apply_strict_product_memory_test_patches(monkeypatch)
    _use_manifest_contract_authority(monkeypatch)
    _use_durable_skill_pinning(monkeypatch)
    _use_durable_runtime_document_store(monkeypatch)
    _use_per_host_continuation_state(monkeypatch)
    _track_host_runtimes(monkeypatch)
    monkeypatch.setenv("LOCAL_WORKSPACE_OBSERVABILITY_OTLP_ENDPOINT", _LKW_TEST_OTLP_ENDPOINT)


@pytest.fixture
def lkw_strict_host(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Explicit host tenant authority plus admissible strict composition.

    Closes every composed harness runtime: its admission thread would keep pytest from exiting.
    """
    monkeypatch.setenv("LOCAL_WORKSPACE_HOST_TENANT_ID", LKW_TEST_HOST_TENANT_ID)
    use_lkw_strict_composition(monkeypatch)
    build = host_runtime_composition.build_harness_host_runtime
    built: list[HarnessHostRuntime] = []

    def _build(*args: Any, **kwargs: Any) -> HarnessHostRuntime:
        runtime = build(*args, **kwargs)
        built.append(runtime)
        return runtime

    monkeypatch.setattr(host_runtime_composition, "build_harness_host_runtime", _build)
    yield LKW_TEST_HOST_TENANT_ID
    for runtime in built:
        runtime.close()


@pytest.fixture
def lkw_admitting_trust_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compose a stub trust admission: the reference launcher refuses NOT_COMPOSED (W-09)."""
    compose = background_worker_main.create_reference_production_process_composition
    monkeypatch.setattr(
        background_worker_main,
        "create_reference_production_process_composition",
        lambda: with_admitting_trust_admission(compose()),
    )


class ResolvedMaterialTestFactory:
    """Base for tenant-connection factory doubles that consume resolved credential material.

    Subclasses implement ``create_integration_with_resolved_credential``.
    """

    credential_resolution_mode = CredentialResolutionMode.RESOLVED_MATERIAL

    def credential_resolution_mode_for(
        self,
        *,
        provider_id: str,
        integration_kind: IntegrationCategory,
    ) -> CredentialResolutionMode:
        return self.credential_resolution_mode

    def create_late_bound_integration(self, **kwargs: object) -> object:
        raise AssertionError("late-bound construction is not expected from a resolved-material factory")


def allow_client_named_tenants(app: FastAPI) -> None:
    """Let one test client act as several tenants.

    For service-level tenant isolation tests only. Strict host tenant binding is
    covered by ``tests/host/test_strict_tenant_routes.py``.
    """
    bind_lkw_tenant_authority(app, LkwTenantAuthority(host_bound_tenant_id=None, require_authenticated_principal=False))
