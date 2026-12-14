# Â© Artur Czarnecki. All rights reserved.

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import ModuleType
from typing import Any

from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search import contracts as adas_contracts
from intergrax.runtime.adaptive.agent_design_search import static_gate as adas_static_gate
from intergrax.runtime.adaptive.agent_design_search import strategies as adas_strategies
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    AgentDesignObjective,
    AggregateResourceLimits,
    BaselineConfigurationRef,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import merge_strategy_configuration_digest
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedVariantStrategy
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft, ProfileVersionStatus
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.utils.attribute_access import optional


def _envelope(tenant_id: str = "tenant-a", workspace_id: str = "ws-a") -> AdasOperationalEnvelope:
    now = datetime.now(UTC)
    return AdasOperationalEnvelope.model_validate(
        {
            "created_at": now,
            "created_by": "operator",
            "tenant_id": tenant_id,
            "workspace_id": workspace_id,
            "accepted_scope_ref": "scope/lab",
            "retention_policy": "lab-default",
            "correlation_id": "corr-1",
            "trace_id": "trace-1",
            "policy_context_id": "policy-1",
        }
    )


def seed_baseline_profile(
    store: InMemoryProfileVersionStore,
    *,
    merge: MergeStrategy = MergeStrategy.LAST_WINS,
    tenant_id: str = "tenant-a",
    version_id: str = "baseline-v1",
) -> BaselineConfigurationRef:
    store.create_from_draft(
        ProfileVersionDraft(
            version_id=version_id,
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            artifact_payload={"merge_strategy": merge.value},
            status=ProfileVersionStatus.ACTIVE,
            created_by="operator",
        ),
        tenant_id=tenant_id,
        task_class="merge-lab",
    )
    digest = merge_strategy_configuration_digest(merge)
    return BaselineConfigurationRef(
        baseline_version_id=version_id,
        baseline_configuration_digest=digest,
        artifact_type=ProfileArtifactType.ORCHESTRATION,
    )


def sample_w1_objective(
    *,
    baseline: BaselineConfigurationRef,
    tenant_id: str = "tenant-a",
    workspace_id: str = "ws-a",
    limits: AggregateResourceLimits | None = None,
) -> AgentDesignObjective:
    now = datetime.now(UTC)
    if limits is None:
        limits = AggregateResourceLimits(
            aggregate_token_allowance=10_000.0,
            aggregate_monetary_allowance=100.0,
            deadline_at=now + timedelta(hours=1),
        )
    return AgentDesignObjective(
        objective_id="obj-w1-lab",
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        task_class="merge-lab",
        target_capability="orchestration.profile",
        envelope=_envelope(tenant_id, workspace_id),
        baseline=baseline,
        goal_summary="W1 merge_strategy LAB",
        success_metric="utility",
        dataset_id="ds-1",
        dataset_content_digest="b" * 64,
        acceptance_criteria_ref="crit-1",
        aggregate_limits=limits,
        created_by="operator",
        created_at=now,
        min_utility_delta=0.01,
    )


def test_rule_based_proposes_concat_when_baseline_last_wins() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = sample_w1_objective(baseline=baseline)
    strategy = RuleBasedVariantStrategy()
    draft = strategy.propose(
        objective=objective,
        search_run_id="run-1",
        baseline=baseline,
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
    )
    assert draft is not None
    assert draft.configuration_delta.replacement_value is MergeStrategy.CONCAT
    assert draft.candidate_configuration_digest == merge_strategy_configuration_digest(MergeStrategy.CONCAT)


def test_no_proposal_when_max_candidates_not_one() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    objective = sample_w1_objective(baseline=baseline).model_copy(update={"max_candidates": 2})
    strategy = RuleBasedVariantStrategy()
    assert (
        strategy.propose(
            objective=objective,
            search_run_id="run-1",
            baseline=baseline,
            baseline_merge_strategy=MergeStrategy.LAST_WINS,
        )
        is None
    )


def _w2(module: ModuleType, name: str) -> Any:
    symbol = optional(module, name, None)
    assert symbol is not None, f"W2 interface missing: {module.__name__}.{name}"
    return symbol


def w2_objective(
    store: InMemoryProfileVersionStore,
    *,
    merge: str = "last_wins",
    max_parallel_nodes: int | None = None,
    max_candidates: int = 3,
    surfaces: tuple[str, ...] = ("merge_strategy", "max_parallel_nodes"),
) -> Any:
    now = datetime.now(UTC)
    payload: dict[str, object] = {"merge_strategy": merge}
    if max_parallel_nodes is not None:
        payload["max_parallel_nodes"] = max_parallel_nodes
    store.create_from_draft(
        ProfileVersionDraft(
            version_id="baseline-w2",
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            artifact_payload=payload,
            status=ProfileVersionStatus.ACTIVE,
            created_by="operator",
        ),
        tenant_id="tenant-a",
        task_class="merge-lab",
    )
    digest = _w2(adas_static_gate, "w2_configuration_digest")(MergeStrategy(merge), max_parallel_nodes)
    return _w2(adas_contracts, "W2AgentDesignObjective").model_validate(
        {
            "objective_id": "obj-w2-lab",
            "tenant_id": "tenant-a",
            "workspace_id": "ws-a",
            "task_class": "merge-lab",
            "target_capability": "orchestration.profile",
            "envelope": _envelope(),
            "baseline": BaselineConfigurationRef(
                baseline_version_id="baseline-w2",
                baseline_configuration_digest=digest,
                artifact_type=ProfileArtifactType.ORCHESTRATION,
            ),
            "goal_summary": "W2 LAB",
            "success_metric": "utility",
            "dataset_id": "ds-1",
            "dataset_content_digest": "b" * 64,
            "acceptance_criteria_ref": "crit-1",
            "admitted_configuration_surface": surfaces,
            "aggregate_limits": {
                "max_candidates": max_candidates,
                "aggregate_token_allowance": 10_000.0,
                "aggregate_monetary_allowance": 100.0,
                "deadline_at": now + timedelta(hours=1),
            },
            "created_by": "operator",
            "created_at": now,
        }
    )


def w2_context(objective: Any, search_run_id: str = "run-w2") -> Any:
    from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignContext

    return AgentDesignContext(
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        objective_id=objective.objective_id,
        search_run_id=search_run_id,
        task_class=objective.task_class,
        correlation_id=objective.envelope.correlation_id,
        trace_id=objective.envelope.trace_id,
    )


def w2_propose(
    objective: Any,
    *,
    merge: str = "last_wins",
    max_parallel_nodes: int | None = None,
    known: frozenset[str] = frozenset(),
) -> tuple[Any, ...]:
    return _w2(adas_strategies, "RuleBasedW2VariantStrategy")().propose(
        objective=objective,
        search_run_id="run-w2",
        context=w2_context(objective),
        baseline_merge_strategy=MergeStrategy(merge),
        baseline_max_parallel_nodes=max_parallel_nodes,
        known_configuration_digests=known,
    )


def test_w2_proposes_distinct_candidates_up_to_cap() -> None:
    objective = w2_objective(InMemoryProfileVersionStore())
    drafts = w2_propose(objective)
    changes = [(d.configuration_delta.admitted_field, d.configuration_delta.replacement_value) for d in drafts]
    assert changes == [("merge_strategy", "concat"), ("max_parallel_nodes", 1)]
    assert [d.configuration_delta.change_scope.value for d in drafts] == ["domain", "invariant"]
    assert len({d.candidate_configuration_digest for d in drafts}) == len(drafts)
    assert len({d.candidate_id for d in drafts}) == len(drafts)
    capped = w2_propose(w2_objective(InMemoryProfileVersionStore(), max_candidates=1))
    assert len(capped) == 1


def test_w2_duplicate_configuration_digest_not_proposed() -> None:
    objective = w2_objective(InMemoryProfileVersionStore())
    first = w2_propose(objective)
    known = frozenset({first[0].candidate_configuration_digest})
    again = w2_propose(objective, known=known)
    digests = [d.candidate_configuration_digest for d in again]
    assert again
    assert not known.intersection(digests)
    assert len(set(digests)) == len(digests)


def test_w2_baseline_equivalent_candidate_not_proposed() -> None:
    objective = w2_objective(InMemoryProfileVersionStore(), merge="concat", max_parallel_nodes=1)
    drafts = w2_propose(objective, merge="concat", max_parallel_nodes=1)
    assert drafts
    for draft in drafts:
        assert draft.candidate_configuration_digest != objective.baseline.baseline_configuration_digest
        assert draft.configuration_delta.replacement_value != draft.configuration_delta.prior_value
