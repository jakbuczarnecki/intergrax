# © Artur Czarnecki. All rights reserved.
# Integrax framework – proprietary and confidential.

"""Compose default RAG managers + profile for Tier-3 wiring."""

from __future__ import annotations

from dataclasses import dataclass

from intergrax.core.plugin_env import discover_plugins_enabled
from intergrax.core.plugins.admission import PluginProvenanceAdmission
from intergrax.integrations.contracts.base import IntegrationCategory, LabSelectorOptIn
from intergrax.integrations.contracts.graph_store import GraphStore as IntegrationGraphStore
from intergrax.integrations.contracts.integration_profile import IntegrationProfile
from intergrax.integrations.registry.factory import resolve_from_profile
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.rag.bootstrap.entry_point_load import (
    RagPluginLoadEvidence,
    bootstrap_rag_chunker_plugin_load_report,
    compose_rag_plugin_load_evidence,
    empty_rag_plugin_load_evidence,
)
from intergrax.rag.bootstrap.hierarchical_bootstrap import resolve_toc_vectorstore_for_profile
from intergrax.rag.contextual.chunk_enricher import ContextualChunkEnricher
from intergrax.rag.embedding.bootstrap.default_embedding_engine import create_default_embedding_manager
from intergrax.rag.embedding.contracts.base_embedding_manager import BaseEmbeddingManager
from intergrax.rag.graph.bootstrap.graph_store_bootstrap import create_rag_graph_store
from intergrax.rag.graph.contracts.graph_store import GraphStore
from intergrax.rag.profiles.rag_profile import RagProfile, rag_profile_from_env
from intergrax.rag.profiles.rag_profile_validator import assert_rag_profile_wiring
from intergrax.rag.rerankers.bootstrap.reranker_bootstrap import (
    create_default_reranker_engine,
    create_default_reranker_registry,
)
from intergrax.rag.rerankers.contracts.base_reranker_manager import BaseRerankerManager
from intergrax.rag.rerankers.re_ranker_manager import ReRankerManager
from intergrax.rag.retrieval.retrieval_service import RetrievalService
from intergrax.rag.retrievers.bootstrap.retriever_bootstrap import (
    create_default_retriever_manager_with_load_report,
)
from intergrax.rag.retrievers.contracts.base_retriever_manager import BaseRetrieverManager
from intergrax.rag.vectorstore.bootstrap.integration_vectorstore import create_vectorstore_manager
from intergrax.rag.vectorstore.contracts.base_vectorstore_manager import BaseVectorstoreManager


@dataclass(frozen=True)
class RagStack:
    profile: RagProfile
    vectorstore_manager: BaseVectorstoreManager
    embedding_manager: BaseEmbeddingManager
    retriever_manager: BaseRetrieverManager
    reranker_manager: BaseRerankerManager
    retrieval_service: RetrievalService
    contextual_enricher: ContextualChunkEnricher | None = None
    graph_store: GraphStore | None = None
    toc_vectorstore_manager: BaseVectorstoreManager | None = None
    plugin_load_evidence: RagPluginLoadEvidence | None = None


def create_default_rag_stack(
    *,
    integration_profile: IntegrationProfile | None = None,
    tenant_id: str | None = None,
    vectorstore_manager: BaseVectorstoreManager | None = None,
    embedding_manager: BaseEmbeddingManager | None = None,
    profile: RagProfile | None = None,
    llm_for_contextual: LLMAdapter | None = None,
    graph_store: GraphStore | None = None,
    embedding_lab_opt_in: LabSelectorOptIn | None = None,
    vectorstore_lab_opt_in: LabSelectorOptIn | None = None,
    composition_fails_closed: bool = False,
    plugin_provenance: PluginProvenanceAdmission | None = None,
    require_plugin_provenance: bool = True,
) -> RagStack:
    profile = profile or rag_profile_from_env()
    graph_slug: str | None = None
    if integration_profile is not None:
        graph_slug = integration_profile.slug_for_category(IntegrationCategory.GRAPH_STORE)
        if graph_slug is None:
            graph_binding = integration_profile.binding_for_field("graph_store")
            if graph_binding is not None:
                graph_slug = graph_binding.resolved_slug()

    assert_rag_profile_wiring(
        profile,
        integration_profile=integration_profile,
        llm_available=llm_for_contextual is not None,
        graph_store_slug=graph_slug,
    )

    if vectorstore_manager is None:
        vectorstore_manager = create_vectorstore_manager(
            profile=integration_profile,
            tenant_id=tenant_id,
            lab_opt_in=vectorstore_lab_opt_in,
            composition_fails_closed=composition_fails_closed,
        )
    if embedding_manager is None:
        embedding_manager = create_default_embedding_manager(
            integration_profile=integration_profile,
            lab_opt_in=embedding_lab_opt_in,
        )

    if graph_store is None and profile.graph_rag_enabled:
        integration_graph_store: IntegrationGraphStore | None = None
        if integration_profile is not None:
            graph_binding = integration_profile.binding_for_field("graph_store")
            if graph_binding is not None:
                resolved = resolve_from_profile(
                    integration_profile,
                    IntegrationCategory.GRAPH_STORE,
                )
                if not isinstance(resolved, IntegrationGraphStore):
                    raise TypeError(f"integration graph store must implement GraphStore, got {type(resolved).__name__}")
                integration_graph_store = resolved
        graph_store = create_rag_graph_store(
            integration_graph_store=integration_graph_store,
            tenant_id=tenant_id,
        )

    toc_vectorstore_manager = resolve_toc_vectorstore_for_profile(
        profile,
        integration_profile=integration_profile,
        tenant_id=tenant_id,
        chunks_store=vectorstore_manager,
        lab_opt_in=vectorstore_lab_opt_in,
        composition_fails_closed=composition_fails_closed,
    )

    discover_entry_points = discover_plugins_enabled()
    retriever_manager, retriever_load_report = create_default_retriever_manager_with_load_report(
        vector_store=vectorstore_manager,
        embedding_manager=embedding_manager,
        graph_store=graph_store,
        profile=profile,
        llm_for_query_expansion=llm_for_contextual,
        toc_vector_store=toc_vectorstore_manager,
        discover_entry_points=discover_entry_points,
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=require_plugin_provenance,
    )
    registry, reranker_load_report = create_default_reranker_registry(
        embedding_manager=embedding_manager,
        integration_profile=integration_profile,
        discover_entry_points=discover_entry_points,
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=require_plugin_provenance,
    )
    reranker_manager = ReRankerManager(
        engine=create_default_reranker_engine(
            embedding_manager=embedding_manager,
            registry=registry,
            discover_entry_points=False,
            plugin_provenance=plugin_provenance,
            require_plugin_provenance=require_plugin_provenance,
        )
    )
    chunker_load_report = bootstrap_rag_chunker_plugin_load_report(
        discover_entry_points=discover_entry_points,
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=require_plugin_provenance,
    )
    plugin_load_evidence = (
        compose_rag_plugin_load_evidence(
            chunker_report=chunker_load_report,
            retriever_report=retriever_load_report,
            reranker_report=reranker_load_report,
        )
        if discover_entry_points
        else empty_rag_plugin_load_evidence()
    )

    contextual: ContextualChunkEnricher | None = None
    if profile.contextual_enrich == "on" and llm_for_contextual is not None:
        contextual = ContextualChunkEnricher(llm_for_contextual)

    retrieval_service = RetrievalService(
        retriever_manager=retriever_manager,
        reranker_manager=reranker_manager if profile.enable_rerank else None,
        profile=profile,
        llm_for_agentic=llm_for_contextual,
    )

    return RagStack(
        profile=profile,
        vectorstore_manager=vectorstore_manager,
        embedding_manager=embedding_manager,
        retriever_manager=retriever_manager,
        reranker_manager=reranker_manager,
        retrieval_service=retrieval_service,
        contextual_enricher=contextual,
        graph_store=graph_store,
        toc_vectorstore_manager=toc_vectorstore_manager,
        plugin_load_evidence=plugin_load_evidence,
    )
