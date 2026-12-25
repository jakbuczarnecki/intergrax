# © Artur Czarnecki. All rights reserved.

"""Tier-3 environment profile for local_workspace_application."""

from __future__ import annotations

import os

from intergrax.applications._shared.skill_wiring import local_workspace_product_skill_profile
from intergrax.applications._shared.strict_host_dependency_concurrency_admission import (
    REFERENCE_STRICT_PRODUCT_TOOL_MAX_CONCURRENT_CALLS,
    build_reference_host_tool_dependency_concurrency_admission,
)
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    ContextProfile,
    HostDeploymentProfile,
)
from intergrax.applications.contracts.graph_spec import (
    ApplicationGraphSpec,
    GraphEdge,
    GraphNode,
)
from intergrax.contracts.execution_terminal import ExecutionTerminalPersistenceProvider
from intergrax.integrations.contracts.binding import IntegrationBinding
from intergrax.integrations.contracts.shipped_manifests import DOCLING, INMEMORY, KAFKA, OTEL, QDRANT, REDIS, SQLITE
from intergrax.integrations.core.manifest import IntegrationManifest
from intergrax.integrations.providers.notification_channel.log.manifest import (
    MANIFEST as LOG_NOTIFICATION_CHANNEL,
)
from intergrax.integrations.providers.object_storage.filesystem.manifest import (
    MANIFEST as FILESYSTEM_OBJECT_STORAGE,
)
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.llm_adapters.registry.profile import llm_profile_from_env

from local_workspace_application.host.message_bus_wiring import (
    local_workspace_message_bus_enabled,
    materialize_local_workspace_message_bus_profile,
)
from local_workspace_application.host.policy_profile import (
    build_local_workspace_policy_rules_profile,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.host.tool_wiring import build_local_workspace_tool_profile


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _local_vector_store_manifest() -> IntegrationManifest:
    raw = (os.getenv("LOCAL_WORKSPACE_VECTOR_STORE") or "qdrant").strip().lower()
    if raw == "inmemory":
        return INMEMORY
    if raw == "qdrant":
        return QDRANT
    raise ValueError("LOCAL_WORKSPACE_VECTOR_STORE must be one of: qdrant, inmemory.")


def build_local_workspace_pipeline_graph_spec() -> ApplicationGraphSpec:
    """Index → search → synthesize orchestration graph for ``local.workspace.pipeline``."""
    return ApplicationGraphSpec(
        nodes=[
            GraphNode(agent_id="local_indexer", contract_id="LocalIndexerAgent"),
            GraphNode(agent_id="local_search", contract_id="LocalSearchAgent"),
            GraphNode(agent_id="local_synthesizer", contract_id="LocalSynthesizerAgent"),
        ],
        edges=[
            GraphEdge(source_agent_id="local_indexer", target_agent_id="local_search"),
            GraphEdge(source_agent_id="local_search", target_agent_id="local_synthesizer"),
        ],
        trigger_capabilities=["local.workspace.pipeline", "local.workspace.synthesize"],
        # The direct synthesize call runs only the synthesizer, but inside a governed execution so the
        # canonical HITL gate can carry the autonomy ASK (AFS-W3-22-P23).
        capability_nodes={"local.workspace.synthesize": ["local_synthesizer"]},
    )


def build_local_workspace_integration_profile(
    settings: LocalWorkspaceBackendSettings | None = None,
) -> IntegrationProfile:
    """Local-first product integrations for LKW.

    Defaults are intentionally local/persistent: SQLite for relational state and
    Qdrant for the RAG vector store. Redis is opt-in until background ingest or
    queue-backed workflows are enabled.
    """

    vector_store = _local_vector_store_manifest()
    enable_redis = _env_bool("LOCAL_WORKSPACE_ENABLE_REDIS", default=False)
    enable_message_bus = local_workspace_message_bus_enabled()
    if enable_message_bus:
        enable_redis = True
    resolved_settings = settings
    if resolved_settings is None:
        candidate_settings = LocalWorkspaceBackendSettings.from_env()
        if not isinstance(candidate_settings, LocalWorkspaceBackendSettings):
            raise TypeError("local workspace settings factory returned an invalid type")
        resolved_settings = candidate_settings
    options: dict[str, dict[str, object]] = {
        OTEL.slug: {},
        SQLITE.slug: {},
        LOG_NOTIFICATION_CHANNEL.slug: {},
        vector_store.slug: {},
        FILESYSTEM_OBJECT_STORAGE.slug: {
            "root_dir": resolved_settings.managed_file_storage_dir,
            "prefix": "",
        },
    }
    if enable_redis:
        options[REDIS.slug] = {}
    if enable_message_bus:
        options[KAFKA.slug] = {}
    options["lkw_host"] = {
        "allowed_read_roots": sorted(resolved_settings.allowed_read_roots),
    }
    embedding_provider = "ollama" if resolved_settings.enable_rag else None
    profile = IntegrationProfile(
        relational_store=IntegrationBinding.from_manifest(SQLITE),
        vector_store=IntegrationBinding.from_manifest(vector_store),
        key_value_cache=(IntegrationBinding.from_manifest(REDIS) if enable_redis else None),
        message_bus=(IntegrationBinding.from_manifest(KAFKA) if enable_message_bus else None),
        object_storage=IntegrationBinding.from_manifest(FILESYSTEM_OBJECT_STORAGE),
        document_parser=IntegrationBinding.from_manifest(DOCLING),
        notification_channel=IntegrationBinding.from_manifest(LOG_NOTIFICATION_CHANNEL),
        observability_backend=IntegrationBinding.from_manifest(OTEL),
        embedding_provider=embedding_provider,
        options=options,
    )
    return materialize_local_workspace_message_bus_profile(profile)


def build_local_workspace_environment_profile(
    settings: LocalWorkspaceBackendSettings | None = None,
) -> ApplicationEnvironmentProfile:
    resolved_settings = settings
    if resolved_settings is None:
        candidate_settings = LocalWorkspaceBackendSettings.from_env()
        if not isinstance(candidate_settings, LocalWorkspaceBackendSettings):
            raise TypeError("local workspace settings factory returned an invalid type")
        resolved_settings = candidate_settings
    integration_profile = build_local_workspace_integration_profile(resolved_settings)
    profile = (
        ApplicationEnvironmentProfile.product_defaults(
            profile_id="local_workspace.product",
        )
        .model_copy(
            update={
                "integration_profile": integration_profile,
                "tool_profile": build_local_workspace_tool_profile(
                    settings=resolved_settings,
                    integration_profile=integration_profile,
                ),
                "skill_profile": local_workspace_product_skill_profile(),
                "context_profile": ContextProfile(
                    enable_rag=True if settings is None else settings.enable_rag,
                    enable_websearch=False,
                ),
                "llm_profile": llm_profile_from_env(prefix="INTERGRAX_LLM"),
            }
        )
        .with_harness_memory()
    )
    profile.reliability_profile = profile.reliability_profile.model_copy(
        update={
            "dependency_concurrency_admission": build_reference_host_tool_dependency_concurrency_admission(
                profile.tool_profile,
                max_concurrent_calls=REFERENCE_STRICT_PRODUCT_TOOL_MAX_CONCURRENT_CALLS,
            ),
            # The host also composes a task checkpoint store; terminal authority stays on the document store.
            "execution_terminal_persistence_provider": ExecutionTerminalPersistenceProvider.DOCUMENT_STORE,
        }
    )
    profile.observability_profile.otel_enabled = True
    profile.observability_profile.debug_surface_override = True
    profile.host_deployment_profile = HostDeploymentProfile(
        lkw_hybrid_daemon_enabled=True,
        lkw_daemon_bind_host="127.0.0.1",
        lkw_daemon_port=8020,
    )
    otel_backend = IntegrationBinding.from_manifest(OTEL)
    profile.integration_profile = profile.integration_profile.model_copy(
        update={
            "observability_backend": otel_backend,
            "options": {**profile.integration_profile.options, OTEL.slug: {}},
        },
    )
    profile.graph_spec = build_local_workspace_pipeline_graph_spec()
    profile.policy_rules = build_local_workspace_policy_rules_profile()
    return profile
