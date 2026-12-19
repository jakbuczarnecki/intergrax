# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Composed runtime config sections (Phase Q-N.8)."""

from __future__ import annotations

from dataclasses import dataclass

from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.rag.embedding.contracts.base_embedding_manager import (
    BaseEmbeddingManager,
)
from intergrax.rag.profiles.rag_profile import RagProfile
from intergrax.rag.rerankers.contracts.base_reranker_manager import BaseRerankerManager
from intergrax.rag.retrieval.retrieval_service import RetrievalService
from intergrax.rag.retrievers.contracts.base_retriever_manager import (
    BaseRetrieverManager,
)
from intergrax.rag.vectorstore.contracts.base_vectorstore_manager import (
    BaseVectorstoreManager,
)
from intergrax.runtime.modality.modality_profile import ModalityProfile
from intergrax.runtime.nexus.config_types import (
    ToolChoiceMode,
    ToolsContextScope,
    ToolSelectionMode,
)
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.policies.runtime_policies import RuntimePolicies
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.tool_planner_protocol import ToolPlannerProtocol
from intergrax.runtime.tools.scope_policy import ToolScopePolicy
from intergrax.tools.core.provider import ToolProvider
from intergrax.tools.registry import ToolProfile
from intergrax.tools.registry.read import ToolRegistryRead
from intergrax.tools.registry.wiring import ToolWiringContext
from intergrax.websearch.service.websearch_config import WebSearchConfig
from intergrax.websearch.service.websearch_executor import WebSearchExecutor


@dataclass
class ModelRuntimeConfig:
    llm_adapter: LLMAdapter
    enable_llm_usage_collection: bool = True


@dataclass
class RetrievalRuntimeConfig:
    embedding_manager: BaseEmbeddingManager | None = None
    vectorstore_manager: BaseVectorstoreManager | None = None
    retriever_manager: BaseRetrieverManager | None = None
    reranker_manager: BaseRerankerManager | None = None
    rag_profile: RagProfile | None = None
    retrieval_service: RetrievalService | None = None
    enable_rag: bool = True
    max_docs_per_query: int = 8
    max_rag_tokens: int = 4096
    rag_score_threshold: float | None = None
    max_longterm_entries_per_query: int = 8
    max_longterm_tokens: int = 4096
    longterm_score_threshold: float | None = None
    enable_user_profile_memory: bool = True
    enable_org_profile_memory: bool = True
    enable_user_longterm_memory: bool = True


@dataclass
class ToolsRuntimeConfig:
    websearch_executor: WebSearchExecutor | None = None
    websearch_config: WebSearchConfig | None = None
    enable_websearch: bool = True
    tool_planner: ToolPlannerProtocol | None = None
    tools_mode: ToolChoiceMode = "auto"
    tools_context_scope: ToolsContextScope = ToolsContextScope.CURRENT_MESSAGE_ONLY
    tool_selection_mode: ToolSelectionMode = ToolSelectionMode.STATIC
    tool_selection_top_k: int = 20
    tool_invoker: RuntimeToolInvoker | None = None
    idempotency_store: IdempotencyStore | None = None
    tool_providers: tuple[ToolProvider, ...] = ()
    tool_profile: ToolProfile | None = None
    tool_registry: ToolRegistryRead | None = None
    tool_wiring_context: ToolWiringContext | None = None
    tool_scope_policy: ToolScopePolicy | None = None
    modality_profile: ModalityProfile | None = None


@dataclass
class TraceRuntimeConfig:
    trace_db_path: str | None = None
    integration_profile: IntegrationProfile | None = None
    runtime_timeout_ms: int | None = None
    max_run_retries: int = 0
    retry_run_on: frozenset[RuntimeErrorCode] = frozenset({RuntimeErrorCode.LLM_ERROR, RuntimeErrorCode.TOOL_ERROR})
    runtime_policies: RuntimePolicies = RuntimePolicies()
    execution_slot_warn_threshold_ms: int | None = None
    hitl_default_message: str | None = None
    production_mode: bool = True
