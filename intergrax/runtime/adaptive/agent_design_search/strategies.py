# © Artur Czarnecki. All rights reserved.

"""W1 deterministic candidate generation strategies."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Protocol
from uuid import uuid4

from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateDraft,
    AgentDesignObjective,
    BaselineConfigurationRef,
    ConfigurationDelta,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    merge_strategy_configuration_digest,
)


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
    ) -> AgentCandidateDraft | None:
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
        candidate_id = f"cand_{uuid4().hex[:24]}"
        delta = ConfigurationDelta(prior_value=baseline_merge_strategy, replacement_value=replacement)
        digest = merge_strategy_configuration_digest(replacement)
        now = datetime.now(UTC)
        return AgentCandidateDraft(
            candidate_id=candidate_id,
            objective_id=objective.objective_id,
            search_run_id=search_run_id,
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            lineage_id=f"lineage_{candidate_id}",
            generated_by="rule_based_variant",
            generation_strategy=self._name,
            design_rationale="W1 deterministic merge_strategy variant",
            baseline=baseline,
            candidate_configuration_digest=digest,
            configuration_delta=delta,
            created_at=now,
        )
