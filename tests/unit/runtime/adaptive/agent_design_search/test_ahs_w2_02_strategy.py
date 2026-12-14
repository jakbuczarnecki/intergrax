# © Artur Czarnecki. All rights reserved.

"""AHS-W2-02: bounded candidate proposal, dedup and context-only scope."""

from __future__ import annotations

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.contracts import W2AggregateResourceLimits
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignContext
from intergrax.runtime.adaptive.agent_design_search.strategies import (
    W2_MAX_CANDIDATES_CAP,
    AgentDesignStrategy,
    ForeignScopeError,
    RuleBasedVariantStrategy,
    RuleBasedW2VariantStrategy,
)
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from tests.unit.runtime.adaptive.agent_design_search.test_strategies import (
    sample_w1_objective,
    seed_baseline_profile,
    w2_objective,
)

pytestmark = pytest.mark.unit


def _ctx(**over: str) -> AgentDesignContext:
    base = {
        "tenant_id": "tenant-a",
        "workspace_id": "ws-a",
        "objective_id": "obj-w2-lab",
        "search_run_id": "run-w2",
        "task_class": "merge-lab",
        "correlation_id": "corr-1",
        "trace_id": "trace-1",
    }
    base.update(over)
    return AgentDesignContext(**base)


def _propose(objective, *, context=None, known=frozenset(), merge="last_wins", width=None):
    return RuleBasedW2VariantStrategy().propose(
        objective=objective,
        search_run_id="run-w2",
        baseline_merge_strategy=MergeStrategy(merge),
        baseline_max_parallel_nodes=width,
        known_configuration_digests=known,
        context=context,
    )


# --- caps (W2D-4) ---


def test_caps_are_declared_and_enforced_by_the_limit_model() -> None:
    limits = W2AggregateResourceLimits.model_fields
    assert limits["max_candidates"].default == 3
    assert limits["max_root_executions"].default == 4
    assert limits["max_search_iterations"].default == 1
    assert limits["max_parallel_trials"].default == 2
    assert W2_MAX_CANDIDATES_CAP == 3


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_candidates", 4),
        ("max_root_executions", 5),
        ("max_search_iterations", 2),
        ("max_parallel_trials", 3),
    ],
)
def test_limits_above_the_cap_are_refused(field: str, value: int) -> None:
    from datetime import UTC, datetime, timedelta

    from pydantic import ValidationError

    kwargs = {
        "aggregate_token_allowance": 1.0,
        "aggregate_monetary_allowance": 1.0,
        "deadline_at": datetime.now(UTC) + timedelta(hours=1),
        field: value,
    }
    with pytest.raises(ValidationError):
        W2AggregateResourceLimits(**kwargs)


@pytest.mark.parametrize("cap", [1, 2, 3])
def test_search_never_proposes_more_than_cap(cap: int) -> None:
    objective = w2_objective(InMemoryProfileVersionStore(), max_candidates=cap)
    assert len(_propose(objective)) <= cap


def test_unvalidated_objective_cannot_exceed_hard_cap() -> None:
    objective = w2_objective(InMemoryProfileVersionStore())
    limits = objective.aggregate_limits.model_construct(
        **{**objective.aggregate_limits.model_dump(), "max_candidates": 9}
    )
    forged = objective.model_construct(**{**dict(objective), "aggregate_limits": limits})
    assert len(_propose(forged)) <= W2_MAX_CANDIDATES_CAP


def test_w1_strategy_refuses_when_cap_is_not_one() -> None:
    baseline = seed_baseline_profile(InMemoryProfileVersionStore())
    objective = sample_w1_objective(baseline=baseline).model_copy(update={"max_candidates": 2})
    assert (
        RuleBasedVariantStrategy().propose(
            objective=objective,
            search_run_id="run-1",
            baseline=baseline,
            baseline_merge_strategy=MergeStrategy.LAST_WINS,
        )
        is None
    )


# --- duplicate and baseline-equivalent proposals ---


def test_known_digests_are_never_readmitted() -> None:
    objective = w2_objective(InMemoryProfileVersionStore())
    first = _propose(objective)
    known = frozenset(d.candidate_configuration_digest for d in first)
    again = _propose(objective, known=known)
    assert first and not known.intersection(d.candidate_configuration_digest for d in again)
    assert len(again) <= W2_MAX_CANDIDATES_CAP


def test_repeated_search_proposals_are_distinct() -> None:
    objective = w2_objective(InMemoryProfileVersionStore())
    drafts = _propose(objective)
    assert len({d.candidate_configuration_digest for d in drafts}) == len(drafts)
    assert len({d.candidate_id for d in drafts}) == len(drafts)


def test_baseline_digest_is_never_proposed() -> None:
    objective = w2_objective(InMemoryProfileVersionStore(), merge="concat", max_parallel_nodes=1)
    baseline_digest = objective.baseline.baseline_configuration_digest
    for draft in _propose(objective, merge="concat", width=1):
        assert draft.candidate_configuration_digest != baseline_digest


def test_baseline_digest_in_known_set_is_not_proposed_even_if_forced() -> None:
    objective = w2_objective(InMemoryProfileVersionStore())
    drafts = _propose(objective)
    forged = objective.baseline.model_copy(
        update={"baseline_configuration_digest": drafts[0].candidate_configuration_digest}
    )
    forged_objective = objective.model_copy(update={"baseline": forged})
    digests = {d.candidate_configuration_digest for d in _propose(forged_objective)}
    assert drafts[0].candidate_configuration_digest not in digests


def test_w1_strategy_never_proposes_baseline_equivalent() -> None:
    baseline = seed_baseline_profile(InMemoryProfileVersionStore())
    objective = sample_w1_objective(baseline=baseline)
    for current in (MergeStrategy.LAST_WINS, MergeStrategy.CONCAT):
        draft = RuleBasedVariantStrategy().propose(
            objective=objective,
            search_run_id="run-1",
            baseline=baseline,
            baseline_merge_strategy=current,
        )
        if draft is not None:
            assert draft.configuration_delta.replacement_value != current


# --- context is the only source of scope ---


def test_matching_context_yields_context_scoped_drafts() -> None:
    objective = w2_objective(InMemoryProfileVersionStore())
    ctx = _ctx()
    drafts = _propose(objective, context=ctx)
    assert drafts
    for draft in drafts:
        assert (draft.tenant_id, draft.workspace_id) == (ctx.tenant_id, ctx.workspace_id)
        assert (draft.objective_id, draft.search_run_id) == (ctx.objective_id, ctx.search_run_id)


@pytest.mark.parametrize(
    "field,value",
    [
        ("tenant_id", "tenant-b"),
        ("workspace_id", "ws-b"),
        ("objective_id", "obj-other"),
        ("search_run_id", "run-other"),
        ("task_class", "other-class"),
    ],
)
def test_w2_foreign_context_is_refused(field: str, value: str) -> None:
    objective = w2_objective(InMemoryProfileVersionStore())
    with pytest.raises(ForeignScopeError, match=field):
        _propose(objective, context=_ctx(**{field: value}))


@pytest.mark.parametrize("field,value", [("tenant_id", "tenant-b"), ("workspace_id", "ws-b"), ("objective_id", "x")])
def test_w1_foreign_context_is_refused(field: str, value: str) -> None:
    baseline = seed_baseline_profile(InMemoryProfileVersionStore())
    objective = sample_w1_objective(baseline=baseline)
    ctx = AgentDesignContext(
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        objective_id=objective.objective_id,
        search_run_id="run-1",
        task_class="merge-lab",
        correlation_id="c",
        trace_id="t",
    ).model_copy(update={field: value})
    with pytest.raises(ForeignScopeError):
        RuleBasedVariantStrategy().propose(
            objective=objective,
            search_run_id="run-1",
            baseline=baseline,
            baseline_merge_strategy=MergeStrategy.LAST_WINS,
            context=ctx,
        )


def test_context_model_is_frozen_closed_and_non_blank() -> None:
    from pydantic import ValidationError

    ctx = _ctx()
    with pytest.raises(ValidationError):
        ctx.tenant_id = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        _ctx(tenant_id="  ")
    with pytest.raises(ValidationError):
        AgentDesignContext(**{**ctx.model_dump(), "extra_scope": "x"})


# --- rule-based only (W2D-3) ---


def test_strategy_is_deterministic_rule_based_and_matches_the_protocol() -> None:
    assert isinstance(RuleBasedVariantStrategy(), object)
    objective = w2_objective(InMemoryProfileVersionStore())
    a = [(d.configuration_delta.admitted_field, d.configuration_delta.replacement_value) for d in _propose(objective)]
    b = [(d.configuration_delta.admitted_field, d.configuration_delta.replacement_value) for d in _propose(objective)]
    assert a == b
    assert {d.generated_by for d in _propose(objective)} == {"rule_based_variant"}
    assert hasattr(AgentDesignStrategy, "propose")
