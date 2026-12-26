# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Tool subset selection before planner schema export (TOOL-ENG-5)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from intergrax.core.plugins.admission import PluginProvenanceAdmission
    from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
    from intergrax.prompts.registry.yaml_registry import YamlPromptRegistry
    from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle

from intergrax.contracts.modality_profile import ModalityProfile, filter_tool_ids_by_modality_profile
from intergrax.rag.embedding.contracts.base_embedding_manager import BaseEmbeddingManager
from intergrax.runtime.nexus.config_types import ToolSelectionMode
from intergrax.runtime.nexus.tools.catalog_dispatch import catalog_tool_ids
from intergrax.runtime.nexus.tools.hierarchical_tool_selector import (
    CategoryRank,
    rank_categories,
    rank_categories_with_llm,
    select_tools_hierarchical,
)
from intergrax.runtime.nexus.tools.tool_catalog_embedder import ToolCatalogEmbedder
from intergrax.skills.execution_binding import (
    SkillExecutionPinningStore,
    resolve_bound_skill_execution,
)
from intergrax.skills.registry import SkillProfile, build_registry_from_profile
from intergrax.skills.registry.runtime import SkillRegistry
from intergrax.skills.skill_execution_recovery import resolve_skill_execution_recovery_required
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.registry import ToolRegistry
from intergrax.tools.registry.read import ToolRegistryRead
from intergrax.tools.search.keyword_ranking import (
    ToolKeywordSearchDocument,
    score_tool_keyword_document,
    tokenize_tool_search_query,
)


@dataclass(frozen=True, slots=True)
class ToolSelectionContext:
    """Inputs for planner tool subset resolution."""

    registry: ToolRegistry
    query: str
    skill_profile: SkillProfile | None = None
    skill_registry: SkillRegistry | None = None
    skill_pinning_store: SkillExecutionPinningStore | None = None
    skill_execution_recovery_required: bool | None = None
    prompt_registry: YamlPromptRegistry | None = None
    host_policy_bundle: RuntimePolicyBundle | None = None
    tenant_id: str | None = None
    plan_allowed_tool_ids: Sequence[str] | None = None
    top_k: int = 20
    max_hierarchy_passes: int = 2
    embedding_manager: BaseEmbeddingManager | None = None
    hierarchical_llm_category_pass: bool = False
    llm_adapter: LLMAdapter | None = None
    skill_prompt_instruction_sink: Callable[[tuple[str, ...]], None] | None = None
    modality_profile: ModalityProfile | None = None
    decision_sink: Callable[[Mapping[str, object]], None] | None = None


class _Abstention(StrEnum):
    """Why no tool is offered as executable."""

    NO_PERMITTED_TOOL = "no_permitted_tool"
    PERMITTED_TOOL_UNAVAILABLE = "permitted_tool_unavailable"
    WRONG_MODALITY = "no_permitted_tool_for_modality"
    NO_RELEVANT_TOOL = "no_goal_relevant_tool"
    RANKING_UNAVAILABLE = "ranking_unavailable"
    PLANNER_CHOSE_NONE = "planner_chose_no_tool"


def _goal_terms(query: str) -> tuple[str, ...]:
    """Query tokens without surrounding punctuation, so ``jira.`` still matches ``jira``."""
    stripped = (token.strip(".,;:!?()[]{}<>\"'`") for token in tokenize_tool_search_query(query))
    return tuple(token for token in stripped if len(token) > 2)


def _permitted_tool_ids(ctx: ToolSelectionContext) -> tuple[str, ...]:
    """Bound tools allowed by the plan restriction and the modality profile, sorted."""
    tool_ids = sorted(item.contract.tool_id for item in ctx.registry.list())
    if ctx.plan_allowed_tool_ids is not None:
        plan_ids = frozenset(catalog_tool_ids(ctx.plan_allowed_tool_ids))
        tool_ids = [tool_id for tool_id in tool_ids if tool_id in plan_ids]
    if ctx.modality_profile is not None:
        return filter_tool_ids_by_modality_profile(tool_ids, ctx.modality_profile)
    return tuple(tool_ids)


def tool_candidate_evidence(
    registry: ToolRegistryRead,
    tool_id: str,
    *,
    eligibility: str,
    chosen: bool,
    reason: str,
    rank: int | None = None,
    score: float | None = None,
) -> dict[str, object]:
    """
    One chosen or rejected candidate of a tool decision.

    Selection never admits: ``admission`` stays ``not_evaluated`` because ToolRuntime
    admits each invocation separately. ``provider_release`` is ``None`` when the registry
    holds no activation provenance, which does not prove vendor independence.
    """
    registered = registry.get(tool_id) if registry.has(tool_id) else None
    activation = registered.activation if registered is not None else None
    return {
        "tool_id": tool_id,
        "version": registered.contract.version if registered is not None else None,
        "eligibility": eligibility,
        "selection": "chosen" if chosen else "rejected",
        "reason": reason,
        "rank": rank,
        "score": score,
        "admission": "not_evaluated",
        "namespace": tool_id.split(".", 1)[0],
        "provider_release": (
            None
            if activation is None
            else {
                "catalog_source_id": activation.catalog_source_id,
                "package_reference": activation.package_reference,
                "version_label": activation.version_label,
            }
        ),
    }


@runtime_checkable
class ToolSelectionStrategy(Protocol):
    """Selects catalog ``tool_id`` values exposed to the tool planner."""

    def select_tool_ids(self, ctx: ToolSelectionContext) -> Sequence[str] | None:
        """
        Return planner allow-list.

        ``None`` means no strategy filter (full registry at invoke time).
        """


class StaticAllowListSelectionStrategy:
    """Use explicit plan ``tool_ids`` when present; otherwise no strategy filter."""

    def select_tool_ids(self, ctx: ToolSelectionContext) -> Sequence[str] | None:
        if ctx.plan_allowed_tool_ids is not None:
            return tuple(ctx.plan_allowed_tool_ids)
        return None


class FullCatalogSelectionStrategy:
    """Never narrow — planner sees the full runtime registry."""

    def select_tool_ids(self, ctx: ToolSelectionContext) -> Sequence[str] | None:
        return None


class SkillPackSelectionStrategy:
    """Resolve enabled skills from ``SkillProfile`` to catalog ``tool_ids``."""

    def select_tool_ids(self, ctx: ToolSelectionContext) -> Sequence[str] | None:
        if ctx.skill_profile is None:
            return ()
        skill_registry = ctx.skill_registry or build_registry_from_profile(ctx.skill_profile)
        resolution = resolve_bound_skill_execution(
            tenant_id=ctx.tenant_id or "",
            skill_profile=ctx.skill_profile,
            skill_registry=skill_registry,
            pinning_store=ctx.skill_pinning_store,
            skill_execution_recovery_required=resolve_skill_execution_recovery_required(
                ctx.skill_execution_recovery_required,
            ),
            prompt_registry=ctx.prompt_registry,
            host_policy_bundle=ctx.host_policy_bundle,
        )
        if ctx.skill_prompt_instruction_sink is not None:
            ctx.skill_prompt_instruction_sink(resolution.prompt_instructions)
        pack = resolution.pack
        if not pack.resolved_skills:
            return ()
        present = tuple(sorted(tool_id for tool_id in pack.tool_ids if ctx.registry.has(tool_id)))
        if ctx.plan_allowed_tool_ids is not None:
            plan_ids = frozenset(catalog_tool_ids(ctx.plan_allowed_tool_ids))
            present = tuple(tool_id for tool_id in present if tool_id in plan_ids)
        return present


class RetrievalTopKSelectionStrategy:
    """
    Keyword overlap rank over permitted tools; return top-k ``tool_id`` values.

    Tools without any goal term are rejected, so the result is empty when nothing permitted
    is relevant. A query without terms carries no relevance signal and keeps id order.
    """

    def select_tool_ids(self, ctx: ToolSelectionContext) -> Sequence[str] | None:
        permitted = _permitted_tool_ids(ctx)
        terms = _goal_terms(ctx.query)
        if not terms:
            return permitted[: ctx.top_k]

        scores = {tool_id: _score_contract(ctx.registry.get(tool_id).contract, terms) for tool_id in permitted}
        relevant = sorted(
            (tool_id for tool_id in permitted if scores[tool_id] > 0),
            key=lambda tool_id: (-scores[tool_id], tool_id),
        )
        return tuple(relevant[: ctx.top_k])


class HierarchicalToolSelectionStrategy:
    """Category-tree two-pass narrowing (TOOL-ENG-14)."""

    def __init__(self, *, max_category_passes: int = 2) -> None:
        self._max_category_passes = max_category_passes
        self.last_categories: tuple[str, ...] = ()
        self.last_tool_ids: tuple[str, ...] = ()

    @property
    def strategy_id(self) -> str:
        return "hierarchical"

    def select_tool_ids(self, ctx: ToolSelectionContext) -> Sequence[str] | None:
        permitted = _permitted_tool_ids(ctx)
        query = " ".join(_goal_terms(ctx.query))
        ranks = rank_categories(ctx.registry, query, allowed_tool_ids=permitted) if permitted else ()
        return self._select_within(ctx, query, permitted, ranks, lexical_relevance=True)

    async def select_tool_ids_async(self, ctx: ToolSelectionContext) -> Sequence[str] | None:
        """Optional LLM category pass when ``ctx.hierarchical_llm_category_pass`` is set."""
        permitted = _permitted_tool_ids(ctx)
        query = " ".join(_goal_terms(ctx.query))
        llm = ctx.llm_adapter if ctx.hierarchical_llm_category_pass else None
        if not permitted:
            ranks = ()
        elif llm is not None:
            ranks = await rank_categories_with_llm(ctx.registry, ctx.query, llm, allowed_tool_ids=permitted)
        else:
            ranks = rank_categories(ctx.registry, query, allowed_tool_ids=permitted)
        return self._select_within(ctx, query, permitted, ranks, lexical_relevance=llm is None)

    def _select_within(
        self,
        ctx: ToolSelectionContext,
        query: str,
        permitted: Sequence[str],
        ranks: Sequence[CategoryRank],
        *,
        lexical_relevance: bool,
    ) -> tuple[str, ...]:
        self.last_categories = tuple(rank.category for rank in ranks[: ctx.max_hierarchy_passes])
        selected: tuple[str, ...] = ()
        if permitted:
            selected = select_tools_hierarchical(
                ctx.registry,
                query,
                top_k=ctx.top_k,
                max_category_passes=ctx.max_hierarchy_passes,
                allowed_tool_ids=permitted,
                category_ranks=ranks,
            )
        if lexical_relevance and query:
            terms = _goal_terms(query)
            selected = tuple(
                tool_id for tool_id in selected if _score_contract(ctx.registry.get(tool_id).contract, terms) > 0
            )
        self.last_tool_ids = selected
        return selected


class SemanticToolIndexSelectionStrategy:
    """Vector similarity top-k over tool metadata (TOOL-ENG-13)."""

    def __init__(self, embedding_manager: BaseEmbeddingManager | None) -> None:
        self._embedding_manager = embedding_manager
        self.last_ranks: tuple[tuple[str, float], ...] = ()

    @property
    def strategy_id(self) -> str:
        return "semantic"

    def select_tool_ids(self, ctx: ToolSelectionContext) -> Sequence[str] | None:
        if self._embedding_manager is None:
            return ()
        permitted = _permitted_tool_ids(ctx)
        if not permitted:
            self.last_ranks = ()
            return ()
        embedder = ToolCatalogEmbedder(self._embedding_manager)
        ranks = embedder.search_registry(
            ctx.registry,
            ctx.query,
            top_k=ctx.top_k,
            allowed_tool_ids=permitted,
        )
        self.last_ranks = tuple((rank.tool_id, rank.score) for rank in ranks)
        return tuple(rank.tool_id for rank in ranks)


def strategy_for_mode(mode: ToolSelectionMode) -> ToolSelectionStrategy:
    if mode == ToolSelectionMode.SKILL_PACK:
        return SkillPackSelectionStrategy()
    if mode in (ToolSelectionMode.RETRIEVAL_TOP_K, ToolSelectionMode.KEYWORD_TOP_K):
        return RetrievalTopKSelectionStrategy()
    if mode == ToolSelectionMode.FULL_CATALOG:
        return FullCatalogSelectionStrategy()
    if mode == ToolSelectionMode.SEMANTIC:
        return SemanticToolIndexSelectionStrategy(None)
    if mode == ToolSelectionMode.HIERARCHICAL:
        return HierarchicalToolSelectionStrategy()
    return StaticAllowListSelectionStrategy()


def resolve_selection_strategy(
    mode: ToolSelectionMode,
    ctx: ToolSelectionContext,
    *,
    strategy_override: ToolSelectionStrategy | None = None,
    entry_point_strategy_id: str | None = None,
    plugin_provenance: PluginProvenanceAdmission | None = None,
    require_plugin_provenance: bool = True,
) -> ToolSelectionStrategy:
    if strategy_override is not None:
        return strategy_override
    if entry_point_strategy_id:
        from intergrax.runtime.nexus.tools.tool_selection_registry import (
            load_tool_selection_strategy,
        )

        loaded = load_tool_selection_strategy(
            entry_point_strategy_id,
            plugin_provenance=plugin_provenance,
            require_plugin_provenance=require_plugin_provenance,
        )
        if loaded is not None:
            return loaded
    if mode == ToolSelectionMode.SEMANTIC:
        return SemanticToolIndexSelectionStrategy(ctx.embedding_manager)
    if mode == ToolSelectionMode.HIERARCHICAL:
        return HierarchicalToolSelectionStrategy(max_category_passes=ctx.max_hierarchy_passes)
    return strategy_for_mode(mode)


def strategy_trace_id(strategy: ToolSelectionStrategy) -> str:
    descriptor = type(strategy).__dict__.get("strategy_id")
    if isinstance(descriptor, property):
        value = descriptor.fget(strategy)  # type: ignore[misc]
        if isinstance(value, str):
            return value
    return type(strategy).__name__


def resolve_planner_allowed_tool_ids(
    mode: ToolSelectionMode,
    ctx: ToolSelectionContext,
    *,
    strategy_override: ToolSelectionStrategy | None = None,
    entry_point_strategy_id: str | None = None,
) -> Sequence[str] | None:
    """
    Combine selection strategy with plan and modality constraints.

    A plan or modality constraint keeps only bound, permitted tools in ranked order.
    Nothing left → empty tuple (planner schema has no tools). The decision, including
    rejected candidates and any abstention reason, goes to ``ctx.decision_sink``.
    """
    strategy = resolve_selection_strategy(
        mode,
        ctx,
        strategy_override=strategy_override,
        entry_point_strategy_id=entry_point_strategy_id,
    )
    strategy_ids = strategy.select_tool_ids(ctx)
    return _constrain_selection(mode, ctx, strategy, strategy_ids)


async def resolve_planner_allowed_tool_ids_async(
    mode: ToolSelectionMode,
    ctx: ToolSelectionContext,
    *,
    strategy_override: ToolSelectionStrategy | None = None,
    entry_point_strategy_id: str | None = None,
) -> Sequence[str] | None:
    """Async resolver — enables optional hierarchical LLM category pass (TOOL-MAINT-01b)."""
    strategy = resolve_selection_strategy(
        mode,
        ctx,
        strategy_override=strategy_override,
        entry_point_strategy_id=entry_point_strategy_id,
    )
    if isinstance(strategy, HierarchicalToolSelectionStrategy) and ctx.hierarchical_llm_category_pass:
        strategy_ids = await strategy.select_tool_ids_async(ctx)
    else:
        strategy_ids = strategy.select_tool_ids(ctx)
    return _constrain_selection(mode, ctx, strategy, strategy_ids)


def _constrain_selection(
    mode: ToolSelectionMode,
    ctx: ToolSelectionContext,
    strategy: ToolSelectionStrategy,
    strategy_ids: Sequence[str] | None,
) -> Sequence[str] | None:
    result = strategy_ids
    if ctx.plan_allowed_tool_ids is not None or ctx.modality_profile is not None:
        permitted = _permitted_tool_ids(ctx)
        if strategy_ids is not None:
            ranked = strategy_ids
        elif ctx.plan_allowed_tool_ids is not None:
            ranked = catalog_tool_ids(ctx.plan_allowed_tool_ids)
        else:
            ranked = permitted
        allowed = frozenset(permitted)
        result = tuple(tool_id for tool_id in ranked if tool_id in allowed)
    if ctx.decision_sink is not None:
        ctx.decision_sink(_selection_decision(mode, ctx, strategy, result))
    return result


def _ranking_dependency(ctx: ToolSelectionContext, strategy: ToolSelectionStrategy) -> str | None:
    """Model or provider component the ranking depends on; ``None`` for lexical or fixed lists."""
    if isinstance(strategy, SemanticToolIndexSelectionStrategy):
        return None if ctx.embedding_manager is None else f"embedding:{type(ctx.embedding_manager).__name__}"
    if isinstance(strategy, HierarchicalToolSelectionStrategy):
        if ctx.hierarchical_llm_category_pass and ctx.llm_adapter is not None:
            return f"llm_category_pass:{type(ctx.llm_adapter).__name__}"
        return None
    lexical_or_fixed = (
        StaticAllowListSelectionStrategy,
        FullCatalogSelectionStrategy,
        SkillPackSelectionStrategy,
        RetrievalTopKSelectionStrategy,
    )
    if isinstance(strategy, lexical_or_fixed):
        return None
    return f"custom_strategy:{type(strategy).__name__}"


def _selection_decision(
    mode: ToolSelectionMode,
    ctx: ToolSelectionContext,
    strategy: ToolSelectionStrategy,
    result: Sequence[str] | None,
) -> dict[str, object]:
    registered = frozenset(item.contract.tool_id for item in ctx.registry.list())
    plan_ids = None
    if ctx.plan_allowed_tool_ids is not None:
        plan_ids = frozenset(catalog_tool_ids(ctx.plan_allowed_tool_ids))
    permitted = _permitted_tool_ids(ctx)
    permitted_set = frozenset(permitted)
    chosen = tuple(tool_id for tool_id in (permitted if result is None else result) if tool_id in registered)
    ranks = {tool_id: index for index, tool_id in enumerate(chosen, start=1)}
    terms = _goal_terms(ctx.query)
    scores: dict[str, float] = {}
    if isinstance(strategy, SemanticToolIndexSelectionStrategy):
        scores = dict(strategy.last_ranks)
    elif isinstance(strategy, (RetrievalTopKSelectionStrategy, HierarchicalToolSelectionStrategy)):
        scores = {tool_id: _score_contract(ctx.registry.get(tool_id).contract, terms) for tool_id in registered}

    candidates: list[dict[str, object]] = []
    for tool_id in sorted(registered | (plan_ids or frozenset())):
        if tool_id not in registered:
            eligibility, reason = "unavailable", "permitted_but_not_bound_in_registry"
        elif plan_ids is not None and tool_id not in plan_ids:
            eligibility, reason = "not_permitted", "outside_plan_restriction"
        elif tool_id not in permitted_set:
            eligibility, reason = "wrong_modality", "refused_by_modality_profile"
        elif tool_id in ranks:
            eligibility, reason = "eligible", f"selected_by_{strategy_trace_id(strategy)}"
        elif terms and scores.get(tool_id) == 0:
            eligibility, reason = "eligible", "no_goal_term_match"
        else:
            eligibility, reason = "eligible", f"not_selected_by_{strategy_trace_id(strategy)}"
        candidates.append(
            tool_candidate_evidence(
                ctx.registry,
                tool_id,
                eligibility=eligibility,
                chosen=tool_id in ranks,
                reason=reason,
                rank=ranks.get(tool_id),
                score=scores.get(tool_id),
            )
        )

    abstention: _Abstention | None = None
    if not chosen:
        if not permitted:
            if plan_ids and not plan_ids & registered:
                abstention = _Abstention.PERMITTED_TOOL_UNAVAILABLE
            elif any(item["eligibility"] == "wrong_modality" for item in candidates):
                abstention = _Abstention.WRONG_MODALITY
            else:
                abstention = _Abstention.NO_PERMITTED_TOOL
        elif isinstance(strategy, SemanticToolIndexSelectionStrategy) and ctx.embedding_manager is None:
            abstention = _Abstention.RANKING_UNAVAILABLE
        else:
            abstention = _Abstention.NO_RELEVANT_TOOL

    return {
        "source": "selection",
        "strategy_id": strategy_trace_id(strategy),
        "selection_mode": mode.value,
        "ranking_dependency": _ranking_dependency(ctx, strategy),
        "chosen_tool_ids": list(chosen),
        "abstention_reason": None if abstention is None else abstention.value,
        "candidates": candidates,
    }


def _tool_keyword_search_document(contract: ToolContract) -> ToolKeywordSearchDocument:
    return ToolKeywordSearchDocument(
        tool_id=contract.tool_id,
        text_parts=tuple(
            part
            for part in (
                contract.description,
                contract.description_short,
                " ".join(contract.tags),
                contract.category,
            )
            if part
        ),
    )


def _score_contract(contract: ToolContract, query_tokens: Sequence[str]) -> int:
    return score_tool_keyword_document(
        _tool_keyword_search_document(contract),
        query_tokens,
    )
