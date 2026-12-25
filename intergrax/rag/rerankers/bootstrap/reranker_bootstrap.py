# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from intergrax.core.plugin_env import resolve_entry_point_discovery
from intergrax.core.plugins.admission import (
    DomainPluginLoadReport,
    PluginProvenanceAdmission,
)
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.contracts.integration_profile import IntegrationProfile
from intergrax.rag.bootstrap.entry_point_load import register_rag_reranker_entry_points
from intergrax.rag.embedding.bootstrap.default_embedding_engine import create_default_embedding_manager
from intergrax.rag.embedding.contracts.base_embedding_manager import BaseEmbeddingManager
from intergrax.rag.rerankers.cache.base_rerank_cache import BaseRerankCache
from intergrax.rag.rerankers.cache.rerank_cache import RerankCache
from intergrax.rag.rerankers.contracts.base_reranker_manager import BaseRerankerManager
from intergrax.rag.rerankers.engine.reranker_engine import RerankerEngine
from intergrax.rag.rerankers.pipeline.reranker_pipeline import RerankerPipeline
from intergrax.rag.rerankers.providers.cohere_reranker import CohereReranker
from intergrax.rag.rerankers.providers.cross_encoder_reranker import CrossEncoderReranker
from intergrax.rag.rerankers.providers.embedding_cosine_reranker import (
    EmbeddingCosineReranker,
)
from intergrax.rag.rerankers.providers.jina_reranker import JinaReranker
from intergrax.rag.rerankers.providers.semantic_reranker import SemanticReranker
from intergrax.rag.rerankers.re_ranker_manager import ReRankerManager
from intergrax.rag.rerankers.registry.reranker_registry import RerankerRegistry


def _register_entry_point_rerankers(
    registry: RerankerRegistry,
    *,
    embedding_manager: BaseEmbeddingManager,
    discover_entry_points: bool | None,
    plugin_provenance: PluginProvenanceAdmission | None,
    require_plugin_provenance: bool,
) -> DomainPluginLoadReport:
    discover_entry_points = resolve_entry_point_discovery(
        discover_entry_points,
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=require_plugin_provenance,
    )

    return register_rag_reranker_entry_points(
        registry,
        embedding_manager=embedding_manager,
        discover_entry_points=discover_entry_points,
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=require_plugin_provenance,
    )


def create_default_reranker_registry(
    *,
    embedding_manager: BaseEmbeddingManager | None = None,
    registry: RerankerRegistry | None = None,
    integration_profile: IntegrationProfile | None = None,
    discover_entry_points: bool | None = None,
    plugin_provenance: PluginProvenanceAdmission | None = None,
    require_plugin_provenance: bool = True,
) -> tuple[RerankerRegistry, DomainPluginLoadReport]:
    """
    Create RerankerRegistry with built-in reranker providers registered.

    Allows dependency override by providing a custom registry.
    """

    discover_entry_points = resolve_entry_point_discovery(
        discover_entry_points,
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=require_plugin_provenance,
    )

    if embedding_manager is None:
        embedding_manager = create_default_embedding_manager()

    if registry is None:
        registry = RerankerRegistry()

        registry.register(
            EmbeddingCosineReranker(
                embedding_manager=embedding_manager,
            )
        )

        registry.register(CrossEncoderReranker())

        registry.register(SemanticReranker())

        preferred = None
        if integration_profile is not None:
            preferred = integration_profile.slug_for_category(IntegrationCategory.RERANK_PROVIDER)

        if preferred in (None, "cohere_rerank"):
            registry.register(CohereReranker())
        if preferred in (None, "jina_rerank"):
            registry.register(JinaReranker())

    load_report = _register_entry_point_rerankers(
        registry,
        embedding_manager=embedding_manager,
        discover_entry_points=discover_entry_points,
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=require_plugin_provenance,
    )

    return registry, load_report


def create_default_reranker_registry_only(
    *,
    embedding_manager: BaseEmbeddingManager | None = None,
    registry: RerankerRegistry | None = None,
    integration_profile: IntegrationProfile | None = None,
    discover_entry_points: bool | None = None,
    plugin_provenance: PluginProvenanceAdmission | None = None,
    require_plugin_provenance: bool = True,
) -> RerankerRegistry:
    """Backward-compatible registry factory without returning load evidence."""
    registry_only, _report = create_default_reranker_registry(
        embedding_manager=embedding_manager,
        registry=registry,
        integration_profile=integration_profile,
        discover_entry_points=discover_entry_points,
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=require_plugin_provenance,
    )
    return registry_only


def create_default_reranker_engine(
    *,
    embedding_manager: BaseEmbeddingManager | None = None,
    registry: RerankerRegistry | None = None,
    cache: BaseRerankCache | None = None,
    discover_entry_points: bool | None = None,
    plugin_provenance: PluginProvenanceAdmission | None = None,
    require_plugin_provenance: bool = True,
) -> RerankerEngine:
    """
    Create RerankerEngine with default reranker providers registered.
    """

    if embedding_manager is None:
        embedding_manager = create_default_embedding_manager()

    if registry is None:
        registry, _load_report = create_default_reranker_registry(
            embedding_manager=embedding_manager,
            discover_entry_points=False,
        )

    _register_entry_point_rerankers(
        registry,
        embedding_manager=embedding_manager,
        discover_entry_points=discover_entry_points,
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=require_plugin_provenance,
    )

    if cache is None:
        cache = RerankCache()

    return RerankerEngine(
        registry=registry,
        cache=cache,
    )


def create_default_reranker_pipeline(
    *,
    embedding_manager: BaseEmbeddingManager | None = None,
    registry: RerankerRegistry | None = None,
    discover_entry_points: bool | None = None,
    plugin_provenance: PluginProvenanceAdmission | None = None,
    require_plugin_provenance: bool = True,
) -> RerankerPipeline:
    """
    Create RerankerPipeline using the default reranker engine.
    """

    if embedding_manager is None:
        embedding_manager = create_default_embedding_manager()

    if registry is None:
        registry, _load_report = create_default_reranker_registry(
            embedding_manager=embedding_manager,
            discover_entry_points=False,
        )

    engine = create_default_reranker_engine(
        embedding_manager=embedding_manager,
        registry=registry,
        discover_entry_points=discover_entry_points,
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=require_plugin_provenance,
    )

    return RerankerPipeline(
        engine=engine,
    )


def create_default_reranker_manager(
    *,
    embedding_manager: BaseEmbeddingManager | None = None,
    engine: RerankerEngine | None = None,
    discover_entry_points: bool | None = None,
    plugin_provenance: PluginProvenanceAdmission | None = None,
    require_plugin_provenance: bool = True,
) -> BaseRerankerManager:
    if engine is None:
        engine = create_default_reranker_engine(
            embedding_manager=embedding_manager,
            discover_entry_points=discover_entry_points,
            plugin_provenance=plugin_provenance,
            require_plugin_provenance=require_plugin_provenance,
        )

    return ReRankerManager(
        engine=engine,
    )
