# © Artur Czarnecki. All rights reserved.

"""Experience-guided deterministic proposals (AHE-W4-04).

Qualified experience only narrows or annotates what the existing rule-based strategies may
propose; it never adds surfaces, values, candidates or permissions.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Protocol

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateDraft,
    AgentDesignObjective,
    BaselineConfigurationRef,
    W2AgentCandidateDraft,
    W2AgentDesignObjective,
)
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import ExperienceDelta, ExperienceOutcome
from intergrax.runtime.adaptive.agent_design_search.experience_memory import (
    ExperienceQuery,
    ExperienceRecall,
)
from intergrax.runtime.adaptive.agent_design_search.experience_usage import (
    ExperienceUsageJournal,
    ExperienceUsageRecord,
    InMemoryExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignContext
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    w2_configuration_digest,
    w2_executed_digest,
)
from intergrax.runtime.adaptive.agent_design_search.strategies import (
    ExplainedProposal,
    RuleBasedVariantStrategy,
    RuleBasedW2VariantStrategy,
    _require_scope,
    admitted_w2_variants,
)


class ExperienceRecaller(Protocol):
    """Recall side of an experience memory: the port-backed default or the LAB procedural adapter."""

    def recall(self, identity: RequestIdentity, query: ExperienceQuery) -> ExperienceRecall: ...


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _recall_for(
    memory: ExperienceRecaller,
    identity: RequestIdentity,
    objective: AgentDesignObjective | W2AgentDesignObjective,
    *,
    reference_time: datetime,
    max_age: timedelta,
) -> ExperienceRecall:
    return memory.recall(
        identity,
        ExperienceQuery(
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            task_class=objective.task_class,
            domain=objective.target_capability,
            reference_time=reference_time,
            max_age=max_age,
        ),
    )


def _supporting_ids(draft: AgentCandidateDraft | W2AgentCandidateDraft, recall: ExperienceRecall) -> tuple[str, ...]:
    """Experience that supports the draft; recorded in the usage journal, never in the rationale."""
    delta = draft.configuration_delta
    supporting = recall.supporting(
        ExperienceDelta(
            surface=delta.admitted_field,
            prior_value=_plain(delta.prior_value),
            replacement_value=_plain(delta.replacement_value),
        )
    )
    return tuple(item.reference.experience_id for item in supporting)


def _record_usage(
    journal: ExperienceUsageJournal,
    *,
    objective: AgentDesignObjective | W2AgentDesignObjective,
    search_run_id: str,
    recall: ExperienceRecall,
    recorded_at: datetime,
    candidate_id: str | None,
    used: tuple[str, ...] = (),
    blocking: tuple[str, ...] = (),
) -> None:
    journal.record(
        ExperienceUsageRecord(
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            objective_id=objective.objective_id,
            search_run_id=search_run_id,
            candidate_id=candidate_id,
            retrieved_experience_ids=tuple(item.reference.experience_id for item in recall.experiences),
            used_experience_ids=used,
            blocking_experience_ids=blocking,
            truncated=recall.truncated,
            recorded_at=recorded_at,
            recall_reason_code=recall.reason_code,
        )
    )


def _plain(value: object) -> str | int | None:
    if isinstance(value, MergeStrategy):
        return value.value
    return value if isinstance(value, str | int) else None


class ExperienceGuidedVariantStrategy:
    """W1 strategy: do not retry a harmful counterexample; record verified support."""

    def __init__(
        self,
        *,
        memory: ExperienceRecaller,
        identity: RequestIdentity,
        base: RuleBasedVariantStrategy | None = None,
        max_age: timedelta = timedelta(days=30),
        clock: Callable[[], datetime] = _utc_now,
        usage: ExperienceUsageJournal | None = None,
    ) -> None:
        self.usage: ExperienceUsageJournal = usage or InMemoryExperienceUsageJournal()
        self._memory = memory
        self._identity = identity
        self._base = base or RuleBasedVariantStrategy()
        self._max_age = max_age
        self._clock = clock

    def propose(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        baseline: BaselineConfigurationRef,
        baseline_merge_strategy: MergeStrategy,
    ) -> AgentCandidateDraft | None:
        return self.propose_explained(
            objective=objective,
            search_run_id=search_run_id,
            baseline=baseline,
            baseline_merge_strategy=baseline_merge_strategy,
        ).draft

    def propose_explained(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        baseline: BaselineConfigurationRef,
        baseline_merge_strategy: MergeStrategy,
    ) -> ExplainedProposal:
        draft = self._base.propose(
            objective=objective,
            search_run_id=search_run_id,
            baseline=baseline,
            baseline_merge_strategy=baseline_merge_strategy,
        )
        if draft is None:
            return ExplainedProposal(None)
        now = self._clock()
        recall = _recall_for(self._memory, self._identity, objective, reference_time=now, max_age=self._max_age)
        delta = ExperienceDelta(
            surface=draft.configuration_delta.admitted_field,
            prior_value=draft.configuration_delta.prior_value.value,
            replacement_value=draft.configuration_delta.replacement_value.value,
        )
        blocked_by = tuple(
            item.reference.experience_id
            for item in recall.experiences
            if item.reference.delta == delta
            and item.reference.outcome is ExperienceOutcome.COUNTEREXAMPLE
            and item.reference.harmful
        )
        proposed = None if blocked_by else draft
        used = () if proposed is None else _supporting_ids(proposed, recall)
        _record_usage(
            self.usage,
            objective=objective,
            search_run_id=search_run_id,
            recall=recall,
            recorded_at=now,
            candidate_id=None if proposed is None else proposed.candidate_id,
            used=used,
            blocking=blocked_by,
        )
        return ExplainedProposal(proposed, blocked_by)


def propose_w2_with_experience(
    *,
    memory: ExperienceRecaller,
    identity: RequestIdentity,
    objective: W2AgentDesignObjective,
    search_run_id: str,
    baseline_merge_strategy: MergeStrategy,
    baseline_max_parallel_nodes: int | None,
    reference_time: datetime,
    max_age: timedelta = timedelta(days=30),
    context: AgentDesignContext,
    base: RuleBasedW2VariantStrategy | None = None,
    usage: ExperienceUsageJournal | None = None,
) -> tuple[W2AgentCandidateDraft, ...]:
    """Exclude harmful counterexamples and rank the rest, so the bounded budget goes to the better variants."""
    # A foreign objective is refused before any memory read.
    _require_scope(
        context,
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        objective_id=objective.objective_id,
        task_class=objective.task_class,
        search_run_id=search_run_id,
    )
    recall = _recall_for(memory, identity, objective, reference_time=reference_time, max_age=max_age)

    def digest_of(delta: ExperienceDelta) -> str | None:
        """Configuration the change yields from this baseline; None when it does not apply to it."""
        if delta.surface == "merge_strategy" and delta.prior_value == baseline_merge_strategy.value:
            return w2_configuration_digest(MergeStrategy(str(delta.replacement_value)), baseline_max_parallel_nodes)
        if (
            delta.surface == "max_parallel_nodes"
            and delta.prior_value == baseline_max_parallel_nodes
            and type(delta.replacement_value) is int
        ):
            return w2_configuration_digest(baseline_merge_strategy, delta.replacement_value)
        return None

    def digests(deltas: frozenset[ExperienceDelta]) -> frozenset[str]:
        return frozenset(found for found in map(digest_of, deltas) if found is not None)

    blocked = digests(recall.blocked_deltas)
    strategy = base or RuleBasedW2VariantStrategy()
    drafts = strategy.propose(
        objective=objective,
        search_run_id=search_run_id,
        baseline_merge_strategy=baseline_merge_strategy,
        baseline_max_parallel_nodes=baseline_max_parallel_nodes,
        context=context,
        known_configuration_digests=blocked,
        preferred_configuration_digests=digests(recall.preferred_deltas),
        deprioritized_configuration_digests=digests(recall.deprioritized_deltas),
    )
    # Blocking is only what really excluded an admitted variant of this objective.
    excluded = blocked & frozenset(
        digest
        for surface, _, _, digest in admitted_w2_variants(
            objective, baseline_merge_strategy, baseline_max_parallel_nodes
        )
        if surface in objective.admitted_configuration_surface
    )
    proposals: list[W2AgentCandidateDraft] = []
    blocking = tuple(
        item.reference.experience_id
        for item in recall.experiences
        if item.reference.outcome is ExperienceOutcome.COUNTEREXAMPLE
        and item.reference.harmful
        and digest_of(item.reference.delta) in excluded
    )
    for draft in drafts:
        if w2_executed_digest(draft.configuration_delta, baseline_merge_strategy, baseline_max_parallel_nodes) in (
            blocked
        ):
            continue
        proposals.append(draft)
        if usage is not None:
            _record_usage(
                usage,
                objective=objective,
                search_run_id=search_run_id,
                recall=recall,
                recorded_at=reference_time,
                candidate_id=draft.candidate_id,
                used=_supporting_ids(draft, recall),
                blocking=blocking,
            )
    if usage is not None and not proposals:
        _record_usage(
            usage,
            objective=objective,
            search_run_id=search_run_id,
            recall=recall,
            recorded_at=reference_time,
            candidate_id=None,
            blocking=blocking,
        )
    return tuple(proposals)
