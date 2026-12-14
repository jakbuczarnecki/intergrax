# © Artur Czarnecki. All rights reserved.

"""Isolated LKW runtime construction for model runtime portability proof."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared.declarative_tool_wiring import (
    LazyDeclarativeCatalogToolInvokerOwner,
    build_declarative_invoker_for_application_host,
)
from intergrax.applications._shared.llm_resolver import resolve_llm_adapter
from intergrax.applications._shared.production_host_composition import (
    bootstrap_production_registry_projection,
)
from intergrax.applications._shared.production_process_composition import (
    create_reference_production_process_composition,
)
from intergrax.applications._shared.reference_production_governance_wiring import (
    wire_governed_reference_production_launcher,
)
from intergrax.applications._shared.reference_runtime_materialization import (
    prepare_reference_runtime_materialization,
)
from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
from intergrax.applications._shared.registry_projection_input_bundle import (
    reference_admission_mutation_id,
)
from intergrax.applications._shared.startup_resource_release import (
    register_startup_failure_release,
    releases_resources_on_startup_failure,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.execution_mode import ExecutionMode
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter

from local_workspace_application.host.host_runtime_composition import (
    LocalWorkspaceHostRuntimeAuthorityError,
    LocalWorkspaceHostTenantBinding,
    build_local_workspace_harness_host_runtime,
    build_local_workspace_host_environment,
)
from local_workspace_application.host.lifecycle import LocalWorkspaceHostLifecycle
from local_workspace_application.host.lkw_task_enricher import (
    build_lkw_combined_task_enricher,
)
from local_workspace_application.host.reference_lifecycle_input import (
    build_local_workspace_reference_lifecycle_input,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.host.task_executor import LocalWorkspaceTaskExecutor
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.model_runtime_proof.config import (
    ModelRuntimeProofConfig,
    apply_env,
    materialize_provider_env,
)
from local_workspace_application.serving.workspace_routes import (
    mount_managed_workspace_routes,
)
from local_workspace_application.workspaces.ask_service import WorkspaceAskService
from local_workspace_application.workspaces.document_store_factory import (
    resolve_lkw_runtime_document_store,
)
from local_workspace_application.workspaces.repository import ManagedWorkspaceRepository
from local_workspace_application.workspaces.sync_runtime import (
    build_managed_workspace_sync_runtime,
)
from local_workspace_application.workspaces.sync_service import (
    ManagedWorkspaceSyncService,
)


@dataclass
class ProofRuntimeSession:
    provider: Literal["ollama", "vllm"] | None
    settings: LocalWorkspaceBackendSettings
    app: FastAPI
    client: TestClient
    repository: ManagedWorkspaceRepository
    task_executor: LocalWorkspaceTaskExecutor
    ask_service: WorkspaceAskService
    llm_adapter: LLMAdapter | None
    harness_runtime: Any
    sync_runtime: Any
    wiring_context: Any
    embedding_manager: Any
    previous_env: dict[str, str | None]
    release_host: Callable[[], None] | None = None

    def close(self) -> None:
        try:
            self.client.close()
        finally:
            try:
                # The composed host also releases its single-writer continuation file.
                if self.release_host is not None:
                    self.release_host()
                else:
                    self.harness_runtime.close()
            finally:
                _restore_env(self.previous_env)


def _restore_env(previous_env: dict[str, str | None]) -> None:
    for key, value in previous_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _activate_reference_registry_projection(
    settings: LocalWorkspaceBackendSettings,
    environment_profile: ApplicationEnvironmentProfile,
) -> MaterializedRegistryProjection:
    """Revision-bound registry authority via the explicit reference deploy/activate lifecycle."""
    composition = create_reference_production_process_composition()
    projection_input, activation_request = build_local_workspace_reference_lifecycle_input(settings)
    launcher, governance = wire_governed_reference_production_launcher(composition, environment_profile)
    stores = composition.agent_platform_runtime.stores
    prepare_reference_runtime_materialization(
        stores,
        projection_input,
        artifact_locator=activation_request.artifact_locator,
    )
    launcher.deploy_and_activate(
        projection_input,
        activation_request,
        principal=governance.principal,
        admission_mutation_id=reference_admission_mutation_id(projection_input.runtime_revision.runtime_revision_id),
    )
    return bootstrap_production_registry_projection(
        application_id=LOCAL_WORKSPACE_APPLICATION_MANIFEST.app_id,
        application_environment_id=environment_profile.profile_id,
        stores=stores,
    )


def _prepare_data_home(config: ModelRuntimeProofConfig) -> Path:
    if config.data_home:
        root = Path(config.data_home)
    else:
        root = Path.cwd() / "build" / "lkw-model-runtime-proof"
    for sub in ("data", "sqlite", "shadow", "docs"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def build_proof_runtime_session(
    config: ModelRuntimeProofConfig,
    *,
    provider: Literal["ollama", "vllm"] | None,
    document_store: DocumentStore | None = None,
    data_home: Path | None = None,
) -> ProofRuntimeSession:
    tracked_keys = (
        "INTERGRAX_LLM_PROVIDER",
        "INTERGRAX_LLM_MODEL",
        "INTERGRAX_DEFAULT_VLLM_BASE_URL",
        "OLLAMA_HOST",
        "INTERGRAX_QDRANT_URL",
        "LOCAL_WORKSPACE_VECTOR_STORE",
        "LOCAL_WORKSPACE_HOST_TENANT_ID",
        "LOCAL_WORKSPACE_ENABLE_RAG",
        "LOCAL_WORKSPACE_ENABLE_RAG_INGEST",
        "LKW_DATA_HOME",
        "INTERGRAX_SQLITE_DATA_DIR",
        "INTERGRAX_SHADOW_ROOT",
        "INTERGRAX_ALLOWED_READ_ROOTS",
        "INTERGRAX_SANDBOX_ROOT",
    )
    previous_env = {key: os.environ.get(key) for key in tracked_keys}
    try:
        return _compose_proof_runtime_session(
            config,
            provider=provider,
            document_store=document_store,
            data_home=data_home,
            previous_env=previous_env,
        )
    except BaseException:
        # A failed composition returns no session to close, so restore the process env here.
        _restore_env(previous_env)
        raise


@releases_resources_on_startup_failure
def _compose_proof_runtime_session(
    config: ModelRuntimeProofConfig,
    *,
    provider: Literal["ollama", "vllm"] | None,
    document_store: DocumentStore | None,
    data_home: Path | None,
    previous_env: dict[str, str | None],
) -> ProofRuntimeSession:
    if provider is not None:
        apply_env(materialize_provider_env(provider=provider, config=config))

    root = data_home or _prepare_data_home(config)
    user_docs = root / "docs"
    sqlite_dir = root / "sqlite"
    shadow_dir = root / "shadow"

    os.environ["LOCAL_WORKSPACE_VECTOR_STORE"] = config.vector_store
    os.environ["LOCAL_WORKSPACE_HOST_TENANT_ID"] = config.tenant_id
    os.environ["LOCAL_WORKSPACE_ENABLE_RAG"] = "true"
    os.environ["LOCAL_WORKSPACE_ENABLE_RAG_INGEST"] = "true"
    os.environ["LKW_DATA_HOME"] = str(root)
    os.environ["INTERGRAX_SQLITE_DATA_DIR"] = str(sqlite_dir)
    os.environ["INTERGRAX_SHADOW_ROOT"] = str(shadow_dir)
    os.environ["INTERGRAX_SANDBOX_ROOT"] = str(root / "sandbox")
    os.environ["INTERGRAX_ALLOWED_READ_ROOTS"] = str(user_docs.resolve())
    os.environ["INTERGRAX_QDRANT_URL"] = (
        os.environ.get("LKW_MODEL_RUNTIME_PROOF_QDRANT_URL", "").strip() or "http://127.0.0.1:6333"
    )

    settings = cast(LocalWorkspaceBackendSettings, LocalWorkspaceBackendSettings.from_env())
    # A strict host needs a durable store: resolve the product's own store when the caller injects
    # none. Without a durable backend the host refuses composition; there is no in-memory fallback.
    store = document_store if document_store is not None else resolve_lkw_runtime_document_store(settings)
    environment_profile = build_local_workspace_host_environment(settings)
    llm_adapter: LLMAdapter | None = None
    if provider is not None:
        llm_adapter = resolve_llm_adapter(environment_profile, tenant_id=config.tenant_id)

    host = build_local_workspace_harness_host_runtime(
        own_indexing_governance=True,
        settings=settings,
        environment=environment_profile,
        tenant_binding=LocalWorkspaceHostTenantBinding(tenant_id=config.tenant_id),
        document_store=store,
        registry_projection=_activate_reference_registry_projection(settings, environment_profile),
    )
    register_startup_failure_release(host.close)
    harness_runtime = host.runtime
    lifecycle = LocalWorkspaceHostLifecycle()
    lifecycle.transition_to_ready()
    lifecycle.set_executor_available(True)
    # Same declarative invoker the product host builds (host/factory.py): it carries the host's
    # meaningful side-effect authorization, so tool calls are governed, not run through a bare invoker.
    side_effect_authorization = harness_runtime.env_wiring.composition.meaningful_side_effect_authorization
    if environment_profile.execution_mode is ExecutionMode.STRICT and side_effect_authorization is None:
        raise LocalWorkspaceHostRuntimeAuthorityError("local_workspace_side_effect_authorization_missing")
    declarative_invoker_owner = LazyDeclarativeCatalogToolInvokerOwner(
        lambda: build_declarative_invoker_for_application_host(
            harness_runtime.env_wiring.tool_wiring,
            environment_profile,
            manifest=LOCAL_WORKSPACE_APPLICATION_MANIFEST,
            agent_registry=harness_runtime.registry,
            tenant_id=host.tenant_binding.tenant_id,
            idempotency_store=harness_runtime.reliability.idempotency_store,
            tool_life_execution_recovery=harness_runtime.tool_life_execution_recovery,
            meaningful_side_effect_authorization=side_effect_authorization,
            policy_bundle=harness_runtime.env_wiring.composition.policy_bundle,
        )
    )

    def _release_host() -> None:
        try:
            declarative_invoker_owner.close()
        finally:
            host.close()

    task_enricher = build_lkw_combined_task_enricher(
        environment_profile,
        default_capability="local.workspace.search",
        agent_checkpoint_store=harness_runtime.agent_checkpoint_store,
        compensation_queue_store=harness_runtime.compensation_queue_store,
        idempotency_store=harness_runtime.reliability.idempotency_store,
        declarative_tool_invoker_factory=declarative_invoker_owner.get,
    )
    task_executor = LocalWorkspaceTaskExecutor(
        harness_runtime.execution,
        task_enricher=task_enricher,
        readiness=lifecycle,
    )
    repository = ManagedWorkspaceRepository(store)
    sync = ManagedWorkspaceSyncService(repository, task_executor)
    sync_runtime = build_managed_workspace_sync_runtime(
        document_store=store,
        sync_service=sync,
        repository=repository,
    )
    app = FastAPI()
    mount_managed_workspace_routes(
        app,
        task_executor=task_executor,
        settings=settings,
        repository=repository,
        sync_runtime=sync_runtime,
        llm_adapter=llm_adapter,
        vectorstore_manager=harness_runtime.env_wiring.tool_wiring.wiring_context.vectorstore_manager,
        object_storage=harness_runtime.env_wiring.tool_wiring.wiring_context.object_storage,
        on_workspace_created=(
            host.provision_workspace_governance if host.collaborative_work_repositories is not None else None
        ),
    )
    ask_service: WorkspaceAskService = app.state.lkw_ask_service
    wiring_context = harness_runtime.env_wiring.tool_wiring.wiring_context
    embedding_manager = wiring_context.embedding_manager
    client = TestClient(app)
    return ProofRuntimeSession(
        provider=provider,
        settings=settings,
        app=app,
        client=client,
        repository=repository,
        task_executor=task_executor,
        ask_service=ask_service,
        llm_adapter=llm_adapter,
        harness_runtime=harness_runtime,
        sync_runtime=sync_runtime,
        wiring_context=wiring_context,
        embedding_manager=embedding_manager,
        previous_env=previous_env,
        release_host=_release_host,
    )
