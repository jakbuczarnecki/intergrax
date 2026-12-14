# © Artur Czarnecki. All rights reserved.

"""Deterministic rule-based candidate generation strategies (W1 and W2 LAB profiles)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable
from uuid import uuid4

from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    W2_SURFACE_CHANGE_SCOPE,
    AdasChangeScope,
    AdasDomainBinding,
    AgentCandidateDraft,
    AgentDesignObjective,
    BaselineConfigurationRef,
    ConfigurationDelta,
    W2AgentCandidateDraft,
    W2AgentDesignObjective,
    W2ConfigurationDelta,
)
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignContext
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    merge_strategy_configuration_digest,
    w2_configuration_digest,
)

W2_MAX_CANDIDATES_CAP = 3  # W2D-4: hard cap per search, independent of the objective value.


class ForeignScopeError(ValueError):
    """The context scope does not match the objective or run a proposal is requested for."""


def _require_scope(
    context: AgentDesignContext,
    *,
    tenant_id: str,
    workspace_id: str,
    objective_id: str,
    task_class: str | None,
    search_run_id: str,
) -> None:
    """Refuse a proposal request whose objective or run lies outside the context scope."""
    mismatched = [
        name
        for name, expected, actual in (
            ("tenant_id", context.tenant_id, tenant_id),
            ("workspace_id", context.workspace_id, workspace_id),
            ("objective_id", context.objective_id, objective_id),
            ("search_run_id", context.search_run_id, search_run_id),
            ("task_class", context.task_class, task_class if task_class is not None else context.task_class),
        )
        if expected != actual
    ]
    if mismatched:
        raise ForeignScopeError("foreign scope refused: " + ", ".join(mismatched))


class AgentDesignStrategy(Protocol):
    """Proposal generation only — no execution or promotion."""

    def propose(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        baseline: BaselineConfigurationRef,
        baseline_merge_strategy: MergeStrategy,
    ) -> AgentCandidateDraft | None: ...


@dataclass(frozen=True, slots=True)
class ExplainedProposal:
    """A proposal, or the experience ids that deliberately withheld it."""

    draft: AgentCandidateDraft | None
    blocked_by: tuple[str, ...] = ()


@runtime_checkable
class ExplainingAgentDesignStrategy(Protocol):
    """A strategy that can tell a deliberate abstention apart from having nothing to propose."""

    def propose_explained(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        baseline: BaselineConfigurationRef,
        baseline_merge_strategy: MergeStrategy,
    ) -> ExplainedProposal: ...


class RuleBasedVariantStrategy:
    """Deterministic single-candidate strategy for W1 merge_strategy LAB witness."""

    def __init__(self, *, generation_strategy: str = "rule_based_w1_merge") -> None:
        self._name = generation_strategy

    def propose(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        baseline: BaselineConfigurationRef,
        baseline_merge_strategy: MergeStrategy,
        context: AgentDesignContext | None = None,
    ) -> AgentCandidateDraft | None:
        if context is not None:
            _require_scope(
                context,
                tenant_id=objective.tenant_id,
                workspace_id=objective.workspace_id,
                objective_id=objective.objective_id,
                task_class=objective.task_class,
                search_run_id=search_run_id,
            )
        if objective.max_candidates != 1:
            return None
        # Propose the complementary merge strategy when baseline is last_wins (default LAB pair).
        if baseline_merge_strategy is MergeStrategy.LAST_WINS:
            replacement = MergeStrategy.CONCAT
        elif baseline_merge_strategy is MergeStrategy.CONCAT:
            replacement = MergeStrategy.LAST_WINS
        else:
            return None
        if replacement not in objective.allowed_merge_strategies:
            return None
        if replacement == baseline_merge_strategy:
            return None
        tenant_id = context.tenant_id if context is not None else objective.tenant_id
        workspace_id = context.workspace_id if context is not None else objective.workspace_id
        candidate_id = f"cand_{uuid4().hex[:24]}"
        delta = ConfigurationDelta(prior_value=baseline_merge_strategy, replacement_value=replacement)
        digest = merge_strategy_configuration_digest(replacement)
        now = datetime.now(UTC)
        return AgentCandidateDraft(
            candidate_id=candidate_id,
            objective_id=objective.objective_id,
            search_run_id=search_run_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            lineage_id=f"lineage_{candidate_id}",
            generated_by="rule_based_variant",
            generation_strategy=self._name,
            design_rationale="W1 deterministic merge_strategy variant",
            baseline=baseline,
            candidate_configuration_digest=digest,
            configuration_delta=delta,
            created_at=now,
        )


class RuleBasedW2VariantStrategy:
    """Deterministic bounded single-delta candidates for the W2 LAB profile."""

    def __init__(self, *, generation_strategy: str = "rule_based_w2_scoped", max_proposals: int = 2) -> None:
        """`max_proposals` defaults to 2 so a composite still fits the 3-candidate cap (W2-04); 3 uses the full cap."""
        if not 1 <= max_proposals <= W2_MAX_CANDIDATES_CAP:
            raise ValueError("max_proposals must be within 1..W2_MAX_CANDIDATES_CAP")
        self._name = generation_strategy
        self._max_proposals = max_proposals

    def propose(
        self,
        *,
        objective: W2AgentDesignObjective,
        search_run_id: str,
        baseline_merge_strategy: MergeStrategy,
        baseline_max_parallel_nodes: int | None,
        context: AgentDesignContext,
        known_configuration_digests: frozenset[str] = frozenset(),
    ) -> tuple[W2AgentCandidateDraft, ...]:
        """Propose from the context scope; a request that lies outside it is refused."""
        _require_scope(
            context,
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            objective_id=objective.objective_id,
            task_class=objective.task_class,
            search_run_id=search_run_id,
        )
        limit = min(objective.aggregate_limits.max_candidates, self._max_proposals, W2_MAX_CANDIDATES_CAP)
        variants: list[tuple[str, str | int | None, str | int, str]] = []
        flip = {
            MergeStrategy.LAST_WINS: MergeStrategy.CONCAT,
            MergeStrategy.CONCAT: MergeStrategy.LAST_WINS,
        }.get(baseline_merge_strategy)
        if flip is not None and flip in objective.allowed_merge_strategies:
            digest = w2_configuration_digest(flip, baseline_max_parallel_nodes)
            variants.append(("merge_strategy", baseline_merge_strategy.value, flip.value, digest))
        for width in sorted(objective.allowed_max_parallel_nodes):
            if width != baseline_max_parallel_nodes:
                digest = w2_configuration_digest(baseline_merge_strategy, width)
                variants.append(("max_parallel_nodes", baseline_max_parallel_nodes, width, digest))

        seen = {objective.baseline.baseline_configuration_digest, *known_configuration_digests}
        drafts: list[W2AgentCandidateDraft] = []
        for surface, prior, replacement, digest in variants:
            if len(drafts) >= limit:
                break
            if surface not in objective.admitted_configuration_surface or digest in seen:
                continue
            seen.add(digest)
            drafts.append(self._draft(objective, context, surface, prior, replacement, digest))
        return tuple(drafts)

    def _draft(
        self,
        objective: W2AgentDesignObjective,
        context: AgentDesignContext,
        surface: str,
        prior: str | int | None,
        replacement: str | int,
        digest: str,
    ) -> W2AgentCandidateDraft:
        scope = W2_SURFACE_CHANGE_SCOPE[surface]
        binding = (
            AdasDomainBinding(
                tenant_id=context.tenant_id,
                workspace_id=context.workspace_id,
                task_class=context.task_class,
            )
            if scope is AdasChangeScope.DOMAIN
            else None
        )
        candidate_id = f"cand_{uuid4().hex[:24]}"
        return W2AgentCandidateDraft(
            candidate_id=candidate_id,
            objective_id=context.objective_id,
            search_run_id=context.search_run_id,
            tenant_id=context.tenant_id,
            workspace_id=context.workspace_id,
            lineage_id=f"lineage_{candidate_id}",
            generated_by="rule_based_variant",
            generation_strategy=self._name,
            design_rationale=f"W2 deterministic {surface} variant",
            baseline=objective.baseline,
            candidate_configuration_digest=digest,
            configuration_delta=W2ConfigurationDelta(
                admitted_field=surface,
                prior_value=prior,
                replacement_value=replacement,
                change_scope=scope,
                domain_binding=binding,
            ),
            created_at=datetime.now(UTC),
        )
