# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from intergrax.contracts.context_assembly import TaskContextAssemblyOptions
from intergrax.runtime.nexus.config_types import (
    ToolChoiceMode,
    ToolInvocationMode,
    ToolsContextScope,
    ToolSelectionMode,
)
from intergrax.runtime.nexus.context.context_budget import ContextBudgetPolicy

if TYPE_CHECKING:
    from intergrax.context.protocols import ContextEngine
    from intergrax.contracts.canonical_inner_governance import (
        CanonicalInnerExecutionGuardPort,
    )
    from intergrax.contracts.dependency_concurrency_admission import (
        DependencyConcurrencyAdmissionConfiguration,
    )
    from intergrax.contracts.host_profile_slices import (
        AdaptiveProfile,
        ApplicationSecurityProfile,
        EvaluationProfile,
    )
    from intergrax.contracts.meaningful_side_effect_authorization import (
        MeaningfulSideEffectAuthorizationPort,
    )
    from intergrax.core.plugins.admission import PluginProvenanceAdmission
    from intergrax.integrations.registry.profile import IntegrationProfile
    from intergrax.llm_adapters.tracking.llm_usage_track import LLMUsageTracker
    from intergrax.runtime.adaptive.profile_resolution import ResolvedProfileVersions
    from intergrax.runtime.adaptive.signal_collector import SignalCollector
    from intergrax.runtime.agent_governance.ports import AgentRuntimeGovernancePort
    from intergrax.runtime.architecture.online_evaluation_registry import (
        OnlineEvaluationRegistry,
    )
    from intergrax.runtime.attestation.buffer import BoundaryEventBuffer
    from intergrax.runtime.attestation.settings import (
        ExecutionBoundaryExportRuntimeSettings,
    )
    from intergrax.runtime.events.event_bus import RuntimeEventBus
    from intergrax.runtime.execution.authority.policy import ExecutionAuthorityPolicy
    from intergrax.runtime.execution.budget.policy import (
        ExecutionBudgetAllocationPolicy,
    )
    from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle

from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.llm_adapters.routing.context_bridge import LLMRoutingRuntimeSnapshot
from intergrax.llm_adapters.routing.contracts import RoutingContext
from intergrax.rag.embedding.contracts.base_embedding_manager import (
    BaseEmbeddingManager,
)
from intergrax.rag.profiles.rag_profile import RagProfile
from intergrax.rag.profiles.runtime_rag_sync import sync_rag_profile_from_runtime_config
from intergrax.rag.rerankers.contracts.base_reranker_manager import BaseRerankerManager
from intergrax.rag.retrieval.retrieval_service import RetrievalService
from intergrax.rag.retrievers.contracts.base_retriever_manager import (
    BaseRetrieverManager,
)
from intergrax.rag.vectorstore.contracts.base_vectorstore_manager import (
    BaseVectorstoreManager,
)
from intergrax.runtime.modality.modality_profile import ModalityProfile
from intergrax.runtime.nexus.budget.budget_models import BudgetPolicy, RunBudget
from intergrax.runtime.nexus.config_sections import (
    ModelRuntimeConfig,
    RetrievalRuntimeConfig,
    ToolsRuntimeConfig,
    TraceRuntimeConfig,
)
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.policies.runtime_policies import RuntimePolicies
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.tool_chain_spec import ToolChainSpec
from intergrax.runtime.nexus.tools.tool_engine_hook import ToolEngineHook
from intergrax.runtime.nexus.tools.tool_invocation_pattern import ToolInvocationPattern
from intergrax.runtime.nexus.tools.tool_planner_protocol import ToolPlannerProtocol
from intergrax.runtime.nexus.tools.tool_selection import ToolSelectionStrategy
from intergrax.runtime.tools.scope_policy import ToolScopePolicy
from intergrax.skills.execution_binding import SkillExecutionPinningStore
from intergrax.skills.registry.profile import SkillProfile
from intergrax.skills.registry.runtime import SkillRegistry
from intergrax.tools.core.provider import ToolProvider
from intergrax.tools.registry import ToolProfile
from intergrax.tools.registry.read import ToolRegistryRead
from intergrax.tools.registry.wiring import ToolWiringContext
from intergrax.websearch.service.websearch_config import WebSearchConfig
from intergrax.websearch.service.websearch_executor import WebSearchExecutor


@dataclass
class RuntimeConfig:
    """
    Global configuration object for the nexus Runtime.

    This configuration defines:
      - Which LLM is used for generation.
      - How RAG (vectorstore-based retrieval) is applied.
      - Whether web search is available as an additional context source.
      - Whether a tools agent (for function/tool calling) can be used.

    The runtime is backend-agnostic and only depends on the abstract
    interfaces defined in the Intergrax framework.
    """

    # ------------------------------------------------------------------
    # CORE MODEL & RAG BACKENDS
    # ------------------------------------------------------------------

    # Primary LLM adapter used for chat-style generation.
    llm_adapter: LLMAdapter

    # Embedding manager used for RAG/document indexing and retrieval.
    embedding_manager: BaseEmbeddingManager | None = None

    # Vectorstore manager providing semantic search over stored chunks.
    vectorstore_manager: BaseVectorstoreManager | None = None

    # Optional full RAG stack (unified retrieval for Nexus ContextBuilder).
    retriever_manager: BaseRetrieverManager | None = None
    reranker_manager: BaseRerankerManager | None = None
    rag_profile: RagProfile | None = None
    retrieval_service: RetrievalService | None = None

    # ------------------------------------------------------------------
    # FEATURE FLAGS
    # ------------------------------------------------------------------

    # Enables Retrieval-Augmented Generation based on stored documents.
    enable_rag: bool = True

    # Enables real-time web search as an additional context layer.
    enable_websearch: bool = True

    # ------------------------------------------------------------------
    # MULTI-TENANCY
    # ------------------------------------------------------------------

    tenant_id: str | None = None
    workspace_id: str | None = None
    llm_routing_context: RoutingContext | None = None
    llm_routing_snapshot: LLMRoutingRuntimeSnapshot | None = None

    # ------------------------------------------------------------------
    # RAG CONFIGURATION
    # ------------------------------------------------------------------

    # Maximum number of retrieved chunks per query.
    max_docs_per_query: int = 8

    # Maximum token budget reserved for RAG content.
    max_rag_tokens: int = 4096

    # Optional semantic score threshold for filtering low-quality hits.
    rag_score_threshold: float | None = None

    # ------------------------------------------------------------------
    # LONG-TERM MEMORY (USER) RETRIEVAL CONFIGURATION
    # ------------------------------------------------------------------

    # Maximum number of long-term memory entries retrieved per query.
    max_longterm_entries_per_query: int = 8

    # Maximum token budget reserved for long-term memory context.
    max_longterm_tokens: int = 4096

    # Optional semantic score threshold for filtering low-quality long-term hits.
    longterm_score_threshold: float | None = None

    # ------------------------------------------------------------------
    # WEB SEARCH CONFIGURATION
    # ------------------------------------------------------------------

    # Pre-configured executor capable of performing web search queries.
    # If None, web search is effectively unavailable.
    websearch_executor: WebSearchExecutor | None = None

    websearch_config: WebSearchConfig | None = None

    # ------------------------------------------------------------------
    # TOOLS / AGENT EXECUTION
    # ------------------------------------------------------------------

    # Optional tools agent responsible for:
    #   - planning tool calls,
    #   - invoking tools,
    #   - merging tool results into the final answer.
    #
    # If None, tools cannot be used regardless of tools_mode.
    tool_planner: ToolPlannerProtocol | None = None

    # High-level policy defining whether tools may or must be used:
    #   - "off": do not use tools at all.
    #   - "auto": runtime may call tools if useful.
    #   - "required": runtime must use at least one tool.
    tools_mode: ToolChoiceMode = "auto"

    # YamlPromptRegistry prompt id for catalog tool planner (ReasoningProfile bridge).
    tool_planner_prompt_id: str = "tools_agent_planner"

    # Registry prompt id for agent-level engine step cognition (ReasoningProfile bridge).
    engine_planner_prompt_id: str = "planner_default"

    # Planner schema narrowing before LLM tool selection (TOOL-ENG-5).
    tool_selection_mode: ToolSelectionMode = ToolSelectionMode.STATIC
    tool_selection_top_k: int = 20
    tool_selection_max_hierarchy_passes: int = 2
    # Opt-in LLM category pass for hierarchical selection (TOOL-MAINT-01b / ADR-TOOL-005 v2).
    tool_selection_hierarchical_llm_pass: bool = False
    # Instance override — takes precedence over tool_selection_mode (TOOL-ENG-31).
    tool_selection_strategy: ToolSelectionStrategy | None = None
    # Entry-point plugin id from intergrax.tool_selection_strategies (TOOL-ENG-26).
    tool_selection_strategy_id: str | None = None

    # Instance override — takes precedence over execution_authority_policy_id (UE-8P2).
    execution_authority_policy: Optional["ExecutionAuthorityPolicy"] = None
    # Entry-point plugin id from intergrax.execution_authority_policies (UE-8P2).
    execution_authority_policy_id: str | None = None

    # Instance override — takes precedence over execution_budget_allocation_policy_id (UE-8B1).
    execution_budget_allocation_policy: Optional["ExecutionBudgetAllocationPolicy"] = None
    # Entry-point plugin id from intergrax.execution_budget_allocation_policies (UE-8B1).
    execution_budget_allocation_policy_id: str | None = None

    # Determines how much contextual information the tool planner receives:
    #
    #   - "current_message_only":
    #       Planner sees only the newest user query.
    #       Useful for strict function-calling, cost optimization
    #       and predictable single-turn behavior.
    #
    #   - "conversation":
    #       Planner sees full conversation history up to this point.
    #
    #   - "full":
    #       Planner receives the same context as the LLM:
    #       system → profile → history → RAG → websearch.
    #
    tools_context_scope: ToolsContextScope = ToolsContextScope.CURRENT_MESSAGE_ONLY

    # Bounded planner→invoke→observe loop inside ToolsStep (TOOL-ENG-6). Default 1 preserves legacy single-pass.
    max_tool_iterations: int = 1

    # Orchestration pattern for multi-call batches (TOOL-ENG-21). None → infer from max_tool_iterations.
    tool_invocation_mode: ToolInvocationMode | None = None

    # Instance override — takes precedence over tool_invocation_mode (TOOL-ENG-24).
    tool_invocation_pattern: ToolInvocationPattern | None = None

    # Entry-point plugin id from intergrax.tool_invocation_patterns (TOOL-ENG-24).
    tool_invocation_pattern_id: str | None = None

    # Fixed pipeline when tool_invocation_mode=deterministic_chain (TOOL-ENG-20).
    tool_chain_spec: ToolChainSpec | None = None

    # Block HIGH/CRITICAL tool traces without explicit approval (TOOL-ENG-7). None → production_mode.
    enforce_high_risk_tool_verify: bool | None = None

    # Per-run adaptive tool mode hook (TOOL-ENG-10).
    tool_engine_hook: ToolEngineHook | None = None

    # Max concurrent read-only tool invocations per batch (TOOL-ENG-9). 1 = always serial.
    max_parallel_tool_calls: int = 8

    # Max planned tool calls per planner round/batch (ENG-4 loop safety; not a RunBudget substitute).
    max_tool_calls_per_round: int = 16

    # Max executions of the same (tool_id, validated input) within one bounded ReAct loop.
    # None disables identical-call repetition protection.
    max_identical_tool_call_repeats: int | None = None

    tool_invoker: RuntimeToolInvoker | None = None

    idempotency_store: IdempotencyStore | None = None

    tool_providers: Sequence[ToolProvider] = ()

    tool_profile: ToolProfile | None = None

    skill_profile: SkillProfile | None = None

    skill_registry: SkillRegistry | None = None

    skill_pinning_store: SkillExecutionPinningStore | None = None

    skill_execution_recovery_required: bool | None = None

    tool_registry: ToolRegistryRead | None = None

    tool_wiring_context: ToolWiringContext | None = None

    modality_profile: ModalityProfile | None = None

    # Optional capability-level tool authorization policy.
    # If None → all tools are allowed (backward compatible behavior).
    tool_scope_policy: Optional["ToolScopePolicy"] = None

    # PLG-07: fail-closed posture (PRODUCT or STRICT); a missing allow-list is then bounded by
    # ``declared_tool_ids`` (empty when not declared) instead of allowing every tool.
    tool_access_fail_closed: bool = False
    declared_tool_ids: Sequence[str] | None = None

    # SEC-06: admission for third-party entry points resolved by id at run time. The default
    # requires it, so a config without a posture refuses an unattested third-party plugin.
    plugin_provenance: Optional["PluginProvenanceAdmission"] = None
    require_plugin_provenance: bool = True

    # NPSC-4 pre-execution agent governance (required when production_mode=True).
    agent_runtime_governance: Optional["AgentRuntimeGovernancePort"] = None

    # GR-3 / GR-10-R8 orchestration inner guard (optional override; composition default when None).
    canonical_inner_execution_guard: Optional["CanonicalInnerExecutionGuardPort"] = None

    # GR-10-R9 orchestration MSE boundary (optional override; composition default when None).
    meaningful_side_effect_authorization: Optional["MeaningfulSideEffectAuthorizationPort"] = None

    dependency_concurrency_admission: Optional["DependencyConcurrencyAdmissionConfiguration"] = None

    # Memory toggles
    enable_user_profile_memory: bool = True
    enable_org_profile_memory: bool = True
    enable_user_longterm_memory: bool = True
    enable_task_memory: bool = False
    memory_retention_days: int | None = None
    memory_scope_boundary: str = "tenant"
    memory_consolidation_mode: str = "manual"
    enable_session_vector_index: bool = False
    include_cross_session_episodic: bool = False
    session_index_top_k: int = 8
    session_index_score_threshold: float | None = None
    vector_index_namespace: str | None = None

    # Context assembly (Phase MEM-1.2, MEM-CTX.1)
    context_budget_policy: Optional["ContextBudgetPolicy"] = None
    task_context_assembly_options: TaskContextAssemblyOptions | None = None
    context_decision_profile: dict[str, object] | None = None

    # ------------------------------------------------------------------
    # MISC METADATA
    # ------------------------------------------------------------------

    # Arbitrary metadata for app-specific instrumentation or tags.
    metadata: dict[str, object] = field(default_factory=dict)

    # Execution Boundary Export (EBE) — unsigned tool-boundary events (partner PoC).
    execution_boundary_export: Optional["ExecutionBoundaryExportRuntimeSettings"] = None
    boundary_event_buffer: Optional["BoundaryEventBuffer"] = None

    # ------------------------------------------------------------------
    # DIAGNOSTICS
    # ------------------------------------------------------------------
    enable_llm_usage_collection: bool = True
    llm_usage_tracker: Optional["LLMUsageTracker"] = None

    # ------------------------------------------------------------------
    # RUNTIME POLICIES
    # ------------------------------------------------------------------

    runtime_timeout_ms: int | None = None

    # Run-level retry (safety net). Defaults to OFF.
    max_run_retries: int = 0

    retry_run_on: frozenset[RuntimeErrorCode] = field(
        default_factory=lambda: frozenset({RuntimeErrorCode.LLM_ERROR, RuntimeErrorCode.TOOL_ERROR})
    )

    runtime_policies: RuntimePolicies = RuntimePolicies()

    # Warn if execution semaphore slot is held longer than this threshold (ms).
    # If None → disabled.
    execution_slot_warn_threshold_ms: int | None = None

    hitl_default_message: str | None = None

    # ------------------------------------------------------------------
    # BUDGET CONTROL
    # ------------------------------------------------------------------

    run_budget: RunBudget | None = None
    budget_policy: BudgetPolicy | None = None

    # ------------------------------------------------------------------
    # TRACING
    # ------------------------------------------------------------------
    trace_db_path: str | None = None
    integration_profile: Optional["IntegrationProfile"] = None

    # Optional sync bus for planner/context events (Phase Q+-N.5, R-Context.2).
    runtime_event_bus: Optional["RuntimeEventBus"] = None

    # Wired by UAEP when session CE is available (UE-6C iterative tool feedback).
    context_engine: Optional["ContextEngine"] = None

    # Tier-3 composed policy (Phase R-Policy); set via applications runtime_config_bridge.
    policy_bundle: Optional["RuntimePolicyBundle"] = None

    # ------------------------------------------------------------------
    # ENVIRONMENT
    # ------------------------------------------------------------------
    production_mode: bool = True
    security_profile: Optional["ApplicationSecurityProfile"] = None
    evaluation_profile: Optional["EvaluationProfile"] = None
    evaluation_registry: Optional["OnlineEvaluationRegistry"] = None
    signal_collector: Optional["SignalCollector"] = None
    adaptive_profile: Optional["AdaptiveProfile"] = None
    resolved_profile_versions: Optional["ResolvedProfileVersions"] = None

    prompt_catalog_path: str | None = None

    # ------------------------------------------------------------------
    # COMPOSED SECTIONS (Phase Q-N.8)
    # ------------------------------------------------------------------

    @property
    def model_section(self) -> ModelRuntimeConfig:
        return ModelRuntimeConfig(
            llm_adapter=self.llm_adapter,
            enable_llm_usage_collection=self.enable_llm_usage_collection,
        )

    @property
    def retrieval_section(self) -> RetrievalRuntimeConfig:
        return RetrievalRuntimeConfig(
            embedding_manager=self.embedding_manager,
            vectorstore_manager=self.vectorstore_manager,
            retriever_manager=self.retriever_manager,
            reranker_manager=self.reranker_manager,
            rag_profile=self.rag_profile,
            retrieval_service=self.retrieval_service,
            enable_rag=self.enable_rag,
            max_docs_per_query=self.max_docs_per_query,
            max_rag_tokens=self.max_rag_tokens,
            rag_score_threshold=self.rag_score_threshold,
            max_longterm_entries_per_query=self.max_longterm_entries_per_query,
            max_longterm_tokens=self.max_longterm_tokens,
            longterm_score_threshold=self.longterm_score_threshold,
            enable_user_profile_memory=self.enable_user_profile_memory,
            enable_org_profile_memory=self.enable_org_profile_memory,
            enable_user_longterm_memory=self.enable_user_longterm_memory,
        )

    @property
    def tools_section(self) -> ToolsRuntimeConfig:
        return ToolsRuntimeConfig(
            websearch_executor=self.websearch_executor,
            websearch_config=self.websearch_config,
            enable_websearch=self.enable_websearch,
            tool_planner=self.tool_planner,
            tools_mode=self.tools_mode,
            tools_context_scope=self.tools_context_scope,
            tool_selection_mode=self.tool_selection_mode,
            tool_selection_top_k=self.tool_selection_top_k,
            tool_invoker=self.tool_invoker,
            idempotency_store=self.idempotency_store,
            tool_providers=tuple(self.tool_providers),
            tool_profile=self.tool_profile,
            tool_registry=self.tool_registry,
            tool_wiring_context=self.tool_wiring_context,
            tool_scope_policy=self.tool_scope_policy,
            modality_profile=self.modality_profile,
        )

    @property
    def trace_section(self) -> TraceRuntimeConfig:
        return TraceRuntimeConfig(
            trace_db_path=self.trace_db_path,
            integration_profile=self.integration_profile,
            runtime_timeout_ms=self.runtime_timeout_ms,
            max_run_retries=self.max_run_retries,
            retry_run_on=self.retry_run_on,
            runtime_policies=self.runtime_policies,
            execution_slot_warn_threshold_ms=self.execution_slot_warn_threshold_ms,
            hitl_default_message=self.hitl_default_message,
            production_mode=self.production_mode,
        )

    def ensure_rag_profile(self) -> RagProfile:
        """Single RAG config surface: RuntimeConfig fields → RagProfile."""
        profile = sync_rag_profile_from_runtime_config(self)
        self.rag_profile = profile
        return profile

    # ------------------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------------------
    def validate(self) -> None:
        """
        Validates config consistency. Keeps the runtime fail-fast and predictable.
        """

        if self.runtime_timeout_ms is not None:
            if not isinstance(self.runtime_timeout_ms, int):
                raise TypeError("runtime_timeout_ms must be an int or None.")

            if self.runtime_timeout_ms <= 0:
                raise ValueError("runtime_timeout_ms must be > 0 when provided.")

        if not isinstance(self.max_run_retries, int):
            raise TypeError("max_run_retries must be an int.")

        if self.max_run_retries < 0:
            raise ValueError("max_run_retries must be >= 0.")

        if not isinstance(self.retry_run_on, frozenset):
            raise TypeError("retry_run_on must be a frozenset[RuntimeErrorCode].")

        for code in self.retry_run_on:
            if not isinstance(code, RuntimeErrorCode):
                raise TypeError("retry_run_on must contain RuntimeErrorCode items only.")

        if self.enable_rag:
            if self.embedding_manager is None or self.vectorstore_manager is None:
                raise ValueError("enable_rag=True requires embedding_manager and vectorstore_manager.")
            self.ensure_rag_profile()

        if self.run_budget is not None:
            if not isinstance(self.run_budget, RunBudget):
                raise TypeError("run_budget must be RunBudget or None.")
            self.run_budget.validate()

            if self.budget_policy is None:
                raise ValueError("budget_policy must be provided when run_budget is set.")

        if self.budget_policy is not None:
            if not isinstance(self.budget_policy, BudgetPolicy):
                raise TypeError("budget_policy must be BudgetPolicy or None.")

        if self.execution_slot_warn_threshold_ms is not None:
            if not isinstance(self.execution_slot_warn_threshold_ms, int):
                raise TypeError("execution_slot_warn_threshold_ms must be int or None.")
            if self.execution_slot_warn_threshold_ms < 0:
                raise ValueError("execution_slot_warn_threshold_ms must be >= 0.")

        if not isinstance(self.max_tool_calls_per_round, int):
            raise TypeError("max_tool_calls_per_round must be an int.")
        if self.max_tool_calls_per_round < 1:
            raise ValueError("max_tool_calls_per_round must be >= 1.")

        if self.max_identical_tool_call_repeats is not None:
            if not isinstance(self.max_identical_tool_call_repeats, int):
                raise TypeError("max_identical_tool_call_repeats must be an int or None.")
            if self.max_identical_tool_call_repeats < 1:
                raise ValueError("max_identical_tool_call_repeats must be >= 1 when provided.")
