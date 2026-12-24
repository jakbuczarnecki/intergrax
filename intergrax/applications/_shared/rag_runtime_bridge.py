# © Artur Czarnecki. All rights reserved.

"""Map RAG stack / tool wiring artifacts to RuntimeConfig (Phase RAG-1)."""

from __future__ import annotations

from dataclasses import replace

from intergrax.applications._shared.rag_lab_opt_in import resolve_rag_bootstrap_lab_opt_ins
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
)
from intergrax.core.plugins.admission import PluginProvenanceAdmission
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.contracts.integration_profile import IntegrationProfile
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.rag.bootstrap.rag_stack_bootstrap import (
    RagStack,
    create_default_rag_stack,
)
from intergrax.rag.profiles.rag_profile import (
    RagProfile,
    production_graph_rag_profile,
    production_rag_profile,
    validate_graph_rag_production_wiring,
)
from intergrax.rag.profiles.runtime_rag_sync import sync_rag_profile_from_runtime_config
from intergrax.rag.profiles.tool_wiring_runtime_sync import (
    apply_rag_from_tool_wiring_context,
)
from intergrax.runtime.execution.host_runtime_config import RuntimeConfig
from intergrax.tools.registry.wiring import ToolWiringContext


def apply_rag_stack_to_runtime_config(
    config: RuntimeConfig,
    stack: RagStack,
) -> RuntimeConfig:
    """Attach composed RAG managers and profile to runtime config."""
    config.vectorstore_manager = stack.vectorstore_manager
    config.embedding_manager = stack.embedding_manager
    config.retriever_manager = stack.retriever_manager
    config.reranker_manager = stack.reranker_manager
    config.retrieval_service = stack.retrieval_service
    config.rag_profile = stack.profile
    sync_rag_profile_from_runtime_config(config, base=stack.profile)
    return config


def resolve_rag_profile_for_environment(
    env: ApplicationEnvironmentProfile,
    *,
    base: RagProfile | None = None,
    integration_profile: IntegrationProfile | None = None,
) -> RagProfile | None:
    """Apply GraphRAG semantic presets; graph provider identity stays on IntegrationProfile."""
    if not env.context_profile.enable_rag:
        return None
    profile = base or production_rag_profile()
    if env.application_profile is ApplicationProfile.PRODUCT:
        graph_slug = (
            integration_profile.slug_for_category(IntegrationCategory.GRAPH_STORE)
            if integration_profile is not None
            else None
        )
        if graph_slug is not None:
            prod = production_graph_rag_profile()
            profile = replace(
                profile,
                graph_rag_enabled=prod.graph_rag_enabled,
                graph_rag_hops=prod.graph_rag_hops,
                graph_indexer_mode=prod.graph_indexer_mode,
            )
            wiring_error = validate_graph_rag_production_wiring(
                profile,
                graph_store_slug=graph_slug,
            )
            if wiring_error is not None:
                raise ValueError(wiring_error)
        else:
            profile = replace(profile, graph_rag_enabled=False)
    return profile


def resolve_rag_stack_for_environment(
    env: ApplicationEnvironmentProfile,
    *,
    tenant_id: str | None,
    integration_profile: IntegrationProfile | None = None,
    llm_adapter: LLMAdapter | None = None,
    plugin_provenance: PluginProvenanceAdmission | None = None,
) -> RagStack | None:
    """Build default RAG stack when context profile enables RAG."""
    if not env.context_profile.enable_rag:
        return None
    profile = integration_profile or env.integration_profile
    rag_profile = resolve_rag_profile_for_environment(env, integration_profile=profile)
    embedding_opt, vector_opt = resolve_rag_bootstrap_lab_opt_ins(env, profile)
    return create_default_rag_stack(
        integration_profile=profile,
        tenant_id=tenant_id,
        llm_for_contextual=llm_adapter,
        profile=rag_profile,
        embedding_lab_opt_in=embedding_opt,
        vectorstore_lab_opt_in=vector_opt,
        composition_fails_closed=wiring_fails_closed(env),
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=wiring_fails_closed(env),
    )


def apply_rag_for_environment(
    config: RuntimeConfig,
    env: ApplicationEnvironmentProfile,
    *,
    tool_wiring_context: ToolWiringContext | None = None,
    plugin_provenance: PluginProvenanceAdmission | None = None,
) -> RuntimeConfig:
    """
    Apply RAG managers to ``RuntimeConfig`` when RAG is enabled.

    Prefers wired ``ToolWiringContext`` managers; otherwise composes a default stack.
    """
    if not config.enable_rag:
        return config
    if tool_wiring_context is not None and tool_wiring_context.vectorstore_manager is not None:
        return apply_rag_from_tool_wiring_context(config, tool_wiring_context)
    stack = resolve_rag_stack_for_environment(
        env,
        tenant_id=config.tenant_id,
        integration_profile=config.integration_profile,
        llm_adapter=config.llm_adapter,
        plugin_provenance=plugin_provenance,
    )
    if stack is None:
        return config
    return apply_rag_stack_to_runtime_config(config, stack)
