# © Artur Czarnecki. All rights reserved.

"""Deterministic rule-based candidate generation strategies (W1 and W2 LAB profiles)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable
from uuid import uuid4

from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.memory.contracts.experience_consent import ExperienceEnvironment
from intergrax.memory.experience_consent_registry import experience_environment_from_env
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
    W2BlindDrawTrace,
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


def _w2_delta(
    context: AgentDesignContext, surface: str, prior: str | int | None, replacement: str | int
) -> W2ConfigurationDelta:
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
    return W2ConfigurationDelta(
        admitted_field=surface,
        prior_value=prior,
        replacement_value=replacement,
        change_scope=scope,
        domain_binding=binding,
    )


def admitted_w2_variants(
    objective: W2AgentDesignObjective,
    baseline_merge_strategy: MergeStrategy,
    baseline_max_parallel_nodes: int | None,
) -> list[tuple[str, str | int | None, str | int, str]]:
    """Every single-delta variant of the objective: surface, prior, replacement, configuration digest."""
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
    return variants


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
        preferred_configuration_digests: frozenset[str] = frozenset(),
        deprioritized_configuration_digests: frozenset[str] = frozenset(),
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
        # Stable order: verified improvements, then untried variants, then those that gave no gain.
        variants = sorted(
            admitted_w2_variants(objective, baseline_merge_strategy, baseline_max_parallel_nodes),
            key=lambda item: (
                0
                if item[3] in preferred_configuration_digests
                else 2
                if item[3] in deprioritized_configuration_digests
                else 1
            ),
        )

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
            configuration_delta=_w2_delta(context, surface, prior, replacement),
            created_at=datetime.now(UTC),
        )


class BlindControlRefused(ValueError):
    """The blind control strategy is a measurement control and runs in the LAB environment only."""


W2Configuration = tuple[MergeStrategy, int | None]


def w2_configuration_label(configuration: W2Configuration) -> str:
    merge, width = configuration
    return f"merge_strategy={merge.value},max_parallel_nodes={'unset' if width is None else width}"


def w2_blind_population(
    objective: W2AgentDesignObjective,
    baseline_merge_strategy: MergeStrategy,
    baseline_max_parallel_nodes: int | None,
) -> tuple[W2Configuration, ...]:
    """Every admitted merge_strategy x max_parallel_nodes configuration except the baseline, canonically ordered."""
    surfaces = objective.admitted_configuration_surface
    merges = {baseline_merge_strategy}
    if "merge_strategy" in surfaces:
        merges.update(objective.allowed_merge_strategies)
    widths: set[int | None] = {baseline_max_parallel_nodes}
    if "max_parallel_nodes" in surfaces:
        widths.update(objective.allowed_max_parallel_nodes)
    population = [
        (merge, width)
        for merge in merges
        for width in widths
        if (merge, width) != (baseline_merge_strategy, baseline_max_parallel_nodes)
    ]
    return tuple(sorted(population, key=w2_configuration_label))


def w2_blind_draw(population: tuple[W2Configuration, ...], *, seed: int, count: int) -> tuple[W2Configuration, ...]:
    """Draw without replacement: order by sha256(seed|configuration) and take the first ``count``.

    The order depends on the seed and the configuration only, so anyone can re-derive it.
    """
    ordered = sorted(
        population,
        key=lambda item: hashlib.sha256(f"{seed}|{w2_configuration_label(item)}".encode()).hexdigest(),
    )
    return tuple(ordered[: max(count, 0)])


class BlindUniformW2Strategy:
    """AHS-W7 control arm: seeded uniform draw over the admitted configurations other than the baseline.

    It reads no diagnosis, probe result, history or experience: ``propose`` takes none of them. It is
    selected by explicit composition only, goes through the same controller, gate, budget, evaluation and
    selection as every strategy, and is refused outside the LAB environment.
    """

    def __init__(
        self,
        *,
        seed: int,
        environment: Callable[[], ExperienceEnvironment] = experience_environment_from_env,
        generation_strategy: str = "blind_uniform_w2",
    ) -> None:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self._seed = seed
        self._environment = environment
        self._name = generation_strategy
        self._require_lab()

    @property
    def seed(self) -> int:
        return self._seed

    def _require_lab(self) -> None:
        if self._environment() is not ExperienceEnvironment.LAB:
            raise BlindControlRefused("the blind control strategy is refused outside the LAB environment")

    def propose(
        self,
        *,
        objective: W2AgentDesignObjective,
        search_run_id: str,
        baseline_merge_strategy: MergeStrategy,
        baseline_max_parallel_nodes: int | None,
        context: AgentDesignContext,
    ) -> tuple[W2AgentCandidateDraft, ...]:
        self._require_lab()
        _require_scope(
            context,
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            objective_id=objective.objective_id,
            task_class=objective.task_class,
            search_run_id=search_run_id,
        )
        population = w2_blind_population(objective, baseline_merge_strategy, baseline_max_parallel_nodes)
        count = min(objective.aggregate_limits.max_candidates, W2_MAX_CANDIDATES_CAP)
        labels = tuple(w2_configuration_label(item) for item in population)
        drafts: list[W2AgentCandidateDraft] = []
        for position, (merge, width) in enumerate(w2_blind_draw(population, seed=self._seed, count=count)):
            deltas: list[W2ConfigurationDelta] = []
            if merge is not baseline_merge_strategy:
                deltas.append(_w2_delta(context, "merge_strategy", baseline_merge_strategy.value, merge.value))
            if width != baseline_max_parallel_nodes and width is not None:
                deltas.append(_w2_delta(context, "max_parallel_nodes", baseline_max_parallel_nodes, width))
            candidate_id = f"cand_{uuid4().hex[:24]}"
            drafts.append(
                W2AgentCandidateDraft(
                    candidate_id=candidate_id,
                    objective_id=context.objective_id,
                    search_run_id=context.search_run_id,
                    tenant_id=context.tenant_id,
                    workspace_id=context.workspace_id,
                    lineage_id=f"lineage_{candidate_id}",
                    generated_by="blind_control",
                    generation_strategy=self._name,
                    design_rationale=f"blind uniform draw seed={self._seed} position={position}",
                    baseline=objective.baseline,
                    candidate_configuration_digest=w2_configuration_digest(merge, width),
                    configuration_delta=deltas[0],
                    additional_delta=deltas[1] if len(deltas) > 1 else None,
                    blind_draw=W2BlindDrawTrace(seed=self._seed, population=labels, position=position),
                    created_at=datetime.now(UTC),
                )
            )
        return tuple(drafts)
