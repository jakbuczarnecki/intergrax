# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.profile_resolution.activation_store import (
    InMemoryActiveEffectiveProfileRevisionStore,
)
from intergrax.applications._shared.profile_resolution.persistence import (
    wire_effective_profile_execution_pinning_store,
    wire_effective_profile_revision_store,
)
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.profile_resolution.errors import EffectiveProfileRevisionError
from intergrax.contracts.execution_mode import ExecutionMode
from intergrax.distributed.source_operation import (
    DocumentStoreSourceOperationCoordinator,
    InProcessSourceOperationCoordinator,
    RagSourceOperationKey,
)
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import ConditionalDocumentStore
from intergrax.rag.vectorstore.contracts.native_vectorstore import VectorStoreScope
from intergrax.rag.vectorstore.vectorstore_manager import VectorstoreManager
from intergrax.runtime.persistence.sqlite_composition import create_sqlite_human_decision_store
from intergrax.tools.providers.rag.source_operation_wiring import (
    bind_source_operation_coordinator,
    shared_source_operation_coordinator,
)

from local_workspace_application.host.continuation_state import (
    LocalWorkspaceContinuationRole,
    open_local_workspace_continuation_state_store,
)
from local_workspace_application.host.environment_profile import (
    build_local_workspace_environment_profile,
)
from local_workspace_application.host.orchestration_decision_requirement_policy import (
    resolve_local_workspace_harness_orchestration_decision_requirement_policy,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_test_composition import (  # noqa: F401
    LKW_TEST_HOST_TENANT_ID,
    lkw_strict_host,
)
from local_workspace_application.workspaces.document_store_factory import (
    resolve_lkw_runtime_document_store,
)
from local_workspace_application.workspaces.repository import ManagedWorkspaceRepository

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("lkw_strict_host")]

_SCOPE = VectorStoreScope(
    tenant_id="tenant-a",
    namespace="namespace-a",
    workspace_id="workspace-a",
)
_SOURCE_ID = "source-a"


class _RestartDurableTestDoubleDocumentStore(InMemoryDocumentStore):
    """TEST DOUBLE: in-memory rows that declare process-restart durability.

    Production strict composition refuses a plain InMemoryDocumentStore; this double only
    stands in for a durable backend (MongoDB, PostgreSQL) so wiring can be exercised offline.
    """

    @property
    def survives_process_restart(self) -> bool:
        return True


def _build_runtime(document_store: InMemoryDocumentStore):
    settings = LocalWorkspaceBackendSettings.from_env()
    env = build_local_workspace_environment_profile(settings)
    return build_harness_host_runtime(
        LOCAL_WORKSPACE_APPLICATION_MANIFEST,
        env,
        settings=settings,
        tenant_id=LKW_TEST_HOST_TENANT_ID,
        registry_projection=build_lkw_test_registry_projection(settings),
        document_store=document_store,
        human_decision_store=create_sqlite_human_decision_store(data_dir=Path(settings.sqlite_data_dir)),
        runtime_events_db_path=Path(tempfile.mkdtemp(prefix="lkw-events-")) / "events.db",
        execution_continuation_state_store=open_local_workspace_continuation_state_store(
            settings, LocalWorkspaceContinuationRole.API
        ),
        orchestration_decision_requirement_policy=(
            resolve_local_workspace_harness_orchestration_decision_requirement_policy()
        ),
    )


def _source_key() -> RagSourceOperationKey:
    return RagSourceOperationKey(
        tenant_id=_SCOPE.tenant_id,
        namespace=_SCOPE.namespace,
        workspace_id=_SCOPE.workspace_id,
        source_id=_SOURCE_ID,
    )


def test_resolve_lkw_runtime_document_store_uses_inmemory_when_configured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data_home = tmp_path / "data"
    data_home.mkdir()
    monkeypatch.setenv("LKW_DATA_HOME", str(data_home))
    monkeypatch.setenv("LOCAL_WORKSPACE_DOCUMENT_STORE_BACKEND", "inmemory")

    settings = LocalWorkspaceBackendSettings.from_env()
    store = resolve_lkw_runtime_document_store(settings)

    assert isinstance(store, InMemoryDocumentStore)


def test_harness_runtime_wires_document_store_into_tool_wiring_context() -> None:
    document_store = _RestartDurableTestDoubleDocumentStore()
    runtime = _build_runtime(document_store)
    wiring_context = runtime.env_wiring.tool_wiring.wiring_context

    assert wiring_context.document_store is document_store


def test_lkw_document_store_satisfies_conditional_document_store() -> None:
    document_store = _RestartDurableTestDoubleDocumentStore()
    runtime = _build_runtime(document_store)

    assert isinstance(
        runtime.env_wiring.tool_wiring.wiring_context.document_store,
        ConditionalDocumentStore,
    )


def test_lkw_runtime_selects_document_store_source_operation_coordinator() -> None:
    document_store = _RestartDurableTestDoubleDocumentStore()
    runtime = _build_runtime(document_store)
    ctx = runtime.env_wiring.tool_wiring.wiring_context

    coordinator = shared_source_operation_coordinator(ctx)

    assert isinstance(coordinator, DocumentStoreSourceOperationCoordinator)
    assert not isinstance(coordinator, InProcessSourceOperationCoordinator)


def test_index_and_retrieve_paths_share_durable_coordinator() -> None:
    document_store = _RestartDurableTestDoubleDocumentStore()
    runtime = _build_runtime(document_store)
    ctx = runtime.env_wiring.tool_wiring.wiring_context
    manager = VectorstoreManager(object(), scope=_SCOPE)

    bind_source_operation_coordinator(ctx, manager)
    ingest_coordinator = shared_source_operation_coordinator(ctx)
    retrieve_coordinator = shared_source_operation_coordinator(ctx)

    assert ingest_coordinator is retrieve_coordinator
    assert isinstance(ingest_coordinator, DocumentStoreSourceOperationCoordinator)


def test_reconstructed_runtime_recovers_active_publication_generation() -> None:
    document_store = _RestartDurableTestDoubleDocumentStore()
    before_runtime = _build_runtime(document_store)
    before_ctx = before_runtime.env_wiring.tool_wiring.wiring_context
    before_coordinator = shared_source_operation_coordinator(before_ctx)
    key = _source_key()
    lease = before_coordinator.acquire(key=key)
    assert lease is not None
    assert before_coordinator.promote_publication(lease=lease)
    active_generation = before_coordinator.active_publication_generation(key=key)
    assert active_generation is not None

    after_runtime = _build_runtime(document_store)
    after_ctx = after_runtime.env_wiring.tool_wiring.wiring_context
    after_coordinator = shared_source_operation_coordinator(after_ctx)

    assert isinstance(after_coordinator, DocumentStoreSourceOperationCoordinator)
    assert after_coordinator.active_publication_generation(key=key) == active_generation


def test_factory_repository_and_tool_wiring_share_document_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data_home = tmp_path / "factory-data"
    data_home.mkdir()
    monkeypatch.setenv("LKW_DATA_HOME", str(data_home))
    monkeypatch.setenv("LOCAL_WORKSPACE_DOCUMENT_STORE_BACKEND", "inmemory")

    settings = LocalWorkspaceBackendSettings.from_env()
    assert isinstance(resolve_lkw_runtime_document_store(settings), InMemoryDocumentStore)
    document_store = _RestartDurableTestDoubleDocumentStore()
    repository = ManagedWorkspaceRepository(document_store)
    runtime = build_harness_host_runtime(
        LOCAL_WORKSPACE_APPLICATION_MANIFEST,
        build_local_workspace_environment_profile(settings),
        settings=settings,
        tenant_id=LKW_TEST_HOST_TENANT_ID,
        registry_projection=build_lkw_test_registry_projection(settings),
        document_store=document_store,
        human_decision_store=create_sqlite_human_decision_store(data_dir=Path(settings.sqlite_data_dir)),
        runtime_events_db_path=Path(tempfile.mkdtemp(prefix="lkw-events-")) / "events.db",
        execution_continuation_state_store=open_local_workspace_continuation_state_store(
            settings, LocalWorkspaceContinuationRole.API
        ),
        orchestration_decision_requirement_policy=(
            resolve_local_workspace_harness_orchestration_decision_requirement_policy()
        ),
    )

    assert repository.document_store is document_store
    assert runtime.env_wiring.tool_wiring.wiring_context.document_store is document_store


def test_without_document_store_runtime_falls_back_to_inprocess_coordinator() -> None:
    # Lab posture: a strict host fails closed without a durable attempt lifecycle store.
    # Profile revision authorities stay durable; only the runtime document store is absent.
    profile_store = InMemoryDocumentStore()
    settings = LocalWorkspaceBackendSettings.from_env()
    env = build_local_workspace_environment_profile(settings).model_copy(
        update={"execution_mode": ExecutionMode.BALANCED, "application_profile": ApplicationProfile.LAB}
    )
    runtime = build_harness_host_runtime(
        LOCAL_WORKSPACE_APPLICATION_MANIFEST,
        env,
        settings=settings,
        tenant_id=LKW_TEST_HOST_TENANT_ID,
        document_store=None,
        human_decision_store=create_sqlite_human_decision_store(data_dir=Path(settings.sqlite_data_dir)),
        execution_continuation_state_store=open_local_workspace_continuation_state_store(
            settings, LocalWorkspaceContinuationRole.API
        ),
        orchestration_decision_requirement_policy=(
            resolve_local_workspace_harness_orchestration_decision_requirement_policy()
        ),
        revision_store=wire_effective_profile_revision_store(document_store=profile_store),
        pinning_store=wire_effective_profile_execution_pinning_store(document_store=profile_store),
        active_store=InMemoryActiveEffectiveProfileRevisionStore(),
    )
    ctx = runtime.env_wiring.tool_wiring.wiring_context

    coordinator = shared_source_operation_coordinator(ctx)

    assert isinstance(coordinator, InProcessSourceOperationCoordinator)


def test_tenant_workspace_source_isolation_in_durable_coordinator() -> None:
    document_store = _RestartDurableTestDoubleDocumentStore()
    runtime = _build_runtime(document_store)
    coordinator = shared_source_operation_coordinator(
        runtime.env_wiring.tool_wiring.wiring_context,
    )
    source_a = _source_key()
    source_b = RagSourceOperationKey(
        tenant_id="tenant-b",
        namespace=_SCOPE.namespace,
        workspace_id=_SCOPE.workspace_id,
        source_id=_SOURCE_ID,
    )
    lease_a = coordinator.acquire(key=source_a)
    assert lease_a is not None
    assert coordinator.promote_publication(lease=lease_a)

    assert coordinator.active_publication_generation(key=source_a) is not None
    assert coordinator.active_publication_generation(key=source_b) is None


def test_production_host_refuses_non_durable_in_memory_document_store() -> None:
    with pytest.raises(EffectiveProfileRevisionError, match="durable effective profile revision store"):
        _build_runtime(InMemoryDocumentStore())
