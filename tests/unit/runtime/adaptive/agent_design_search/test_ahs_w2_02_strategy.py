# © Artur Czarnecki. All rights reserved.

"""AHS-W2-02: bounded candidate proposal, dedup and context-only scope."""

from __future__ import annotations

import inspect
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    W2_MAX_ROOT_EXECUTIONS,
    W2AggregateResourceLimits,
)
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignContext
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasAdmissionContext
from intergrax.runtime.adaptive.agent_design_search.strategies import (
    W2_MAX_CANDIDATES_CAP,
    AgentDesignStrategy,
    ForeignScopeError,
    RuleBasedVariantStrategy,
    RuleBasedW2VariantStrategy,
)
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from pydantic import ValidationError
from tests.unit.runtime.adaptive.agent_design_search.test_strategies import (
    sample_w1_objective,
    seed_baseline_profile,
    w2_context,
    w2_objective,
)
from tests.unit.runtime.adaptive.agent_design_search.test_w2_search import _lab, _Port, _run

pytestmark = pytest.mark.unit


def _propose(
    objective: Any,
    *,
    context: Any = None,
    known: frozenset[str] = frozenset(),
    merge: str = "last_wins",
    width: int | None = None,
    strategy: RuleBasedW2VariantStrategy | None = None,
) -> tuple[Any, ...]:
    return (strategy or RuleBasedW2VariantStrategy()).propose(
        objective=objective,
        search_run_id="run-w2",
        baseline_merge_strategy=MergeStrategy(merge),
        baseline_max_parallel_nodes=width,
        known_configuration_digests=known,
        context=context if context is not None else w2_context(objective),
    )


def _changes(drafts: tuple[Any, ...]) -> list[tuple[str, Any]]:
    return [(d.configuration_delta.admitted_field, d.configuration_delta.replacement_value) for d in drafts]


# --- caps (W2D-4) ---


def test_caps_are_declared_by_the_limit_model() -> None:
    fields = W2AggregateResourceLimits.model_fields
    assert fields["max_candidates"].default == 3
    assert fields["max_root_executions"].default == 4
    assert fields["max_search_iterations"].default == 1
    assert fields["max_parallel_trials"].default == 2
    assert W2_MAX_CANDIDATES_CAP == 3


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_candidates", 4),
        ("max_root_executions", W2_MAX_ROOT_EXECUTIONS + 1),
        ("max_search_iterations", 2),
        ("max_parallel_trials", 3),
    ],
)
def test_limits_above_the_cap_are_refused(field: str, value: int) -> None:
    kwargs: dict[str, Any] = {
        "aggregate_token_allowance": 1.0,
        "aggregate_monetary_allowance": 1.0,
        "deadline_at": datetime.now(UTC) + timedelta(hours=1),
        field: value,
    }
    with pytest.raises(ValidationError):
        W2AggregateResourceLimits(**kwargs)


@pytest.mark.parametrize("cap", [1, 2, 3])
def test_search_never_proposes_more_than_the_objective_cap(cap: int) -> None:
    objective = w2_objective(InMemoryProfileVersionStore(), max_candidates=cap)
    strategy = RuleBasedW2VariantStrategy(max_proposals=3)
    assert len(_propose(objective, strategy=strategy)) == cap


def test_strategy_reaches_the_cap_of_three_distinct_candidates() -> None:
    # Baseline width unset: merge flip plus widths 1, 2 and 4 give four non-baseline variants.
    objective = w2_objective(InMemoryProfileVersionStore(), max_candidates=3)
    drafts = _propose(objective, strategy=RuleBasedW2VariantStrategy(max_proposals=3))
    assert len(drafts) == 3
    assert len({d.candidate_configuration_digest for d in drafts}) == 3


def test_hard_cap_clamps_an_unvalidated_objective_and_strategy() -> None:
    # Discriminates the W2_MAX_CANDIDATES_CAP term: four variants exist, so without the clamp four are proposed.
    objective = w2_objective(InMemoryProfileVersionStore())
    limits = objective.aggregate_limits.model_construct(
        **{**objective.aggregate_limits.model_dump(), "max_candidates": 9}
    )
    forged = objective.model_construct(**{**dict(objective), "aggregate_limits": limits})
    strategy = RuleBasedW2VariantStrategy(max_proposals=3)
    strategy._max_proposals = 9  # noqa: SLF001
    drafts = _propose(forged, strategy=strategy)
    assert len(drafts) == W2_MAX_CANDIDATES_CAP


@pytest.mark.parametrize("value", [0, 4])
def test_max_proposals_outside_the_cap_is_refused(value: int) -> None:
    with pytest.raises(ValueError, match="max_proposals"):
        RuleBasedW2VariantStrategy(max_proposals=value)


# --- duplicate and baseline-equivalent proposals ---


def test_known_digests_are_never_readmitted() -> None:
    objective = w2_objective(InMemoryProfileVersionStore())
    first = _propose(objective)
    known = frozenset(d.candidate_configuration_digest for d in first)
    again = _propose(objective, known=known, strategy=RuleBasedW2VariantStrategy(max_proposals=3))
    assert first
    assert again
    assert not known.intersection(d.candidate_configuration_digest for d in again)


def test_proposals_are_distinct_by_digest_and_identity() -> None:
    drafts = _propose(w2_objective(InMemoryProfileVersionStore()), strategy=RuleBasedW2VariantStrategy(max_proposals=3))
    assert len({d.candidate_configuration_digest for d in drafts}) == len(drafts)
    assert len({d.candidate_id for d in drafts}) == len(drafts)


def test_baseline_equivalent_variants_are_excluded_exactly() -> None:
    # Baseline concat with width 1: the only non-baseline variants are last_wins, width 2 and width 4.
    objective = w2_objective(InMemoryProfileVersionStore(), merge="concat", max_parallel_nodes=1)
    drafts = _propose(objective, merge="concat", width=1, strategy=RuleBasedW2VariantStrategy(max_proposals=3))
    assert _changes(drafts) == [
        ("merge_strategy", "last_wins"),
        ("max_parallel_nodes", 2),
        ("max_parallel_nodes", 4),
    ]
    baseline_digest = objective.baseline.baseline_configuration_digest
    assert all(d.candidate_configuration_digest != baseline_digest for d in drafts)


def test_a_variant_that_equals_the_baseline_digest_is_not_admitted() -> None:
    objective = w2_objective(InMemoryProfileVersionStore())
    first = _propose(objective)[0]
    forged_baseline = objective.baseline.model_copy(
        update={"baseline_configuration_digest": first.candidate_configuration_digest}
    )
    forged = objective.model_copy(update={"baseline": forged_baseline})
    digests = {d.candidate_configuration_digest for d in _propose(forged)}
    assert digests
    assert first.candidate_configuration_digest not in digests


def test_w1_strategy_proposes_the_complement_and_never_the_baseline() -> None:
    baseline = seed_baseline_profile(InMemoryProfileVersionStore())
    objective = sample_w1_objective(baseline=baseline)
    for current, complement in (
        (MergeStrategy.LAST_WINS, MergeStrategy.CONCAT),
        (MergeStrategy.CONCAT, MergeStrategy.LAST_WINS),
    ):
        draft = RuleBasedVariantStrategy().propose(
            objective=objective, search_run_id="run-1", baseline=baseline, baseline_merge_strategy=current
        )
        assert draft is not None
        assert draft.configuration_delta.replacement_value == complement
        assert draft.configuration_delta.replacement_value != current


# --- context is the only source of scope ---


def test_w2_drafts_carry_the_context_scope_not_the_objective_scope() -> None:
    objective = w2_objective(InMemoryProfileVersionStore())
    # Same values by construction, so a draft field equal to the context proves nothing alone; the
    # context is required and checked, and the draft identifiers are read from it.
    ctx = w2_context(objective)
    drafts = _propose(objective, context=ctx, strategy=RuleBasedW2VariantStrategy(max_proposals=3))
    assert drafts
    for draft in drafts:
        assert (draft.tenant_id, draft.workspace_id) == (ctx.tenant_id, ctx.workspace_id)
        assert (draft.objective_id, draft.search_run_id) == (ctx.objective_id, ctx.search_run_id)
        binding = draft.configuration_delta.domain_binding
        if binding is not None:
            assert (binding.tenant_id, binding.workspace_id, binding.task_class) == (
                ctx.tenant_id,
                ctx.workspace_id,
                ctx.task_class,
            )


def test_w2_call_without_a_context_is_refused() -> None:
    objective = w2_objective(InMemoryProfileVersionStore())
    with pytest.raises(TypeError, match="context"):
        RuleBasedW2VariantStrategy().propose(  # type: ignore[call-arg]
            objective=objective,
            search_run_id="run-w2",
            baseline_merge_strategy=MergeStrategy.LAST_WINS,
            baseline_max_parallel_nodes=None,
        )


@pytest.mark.parametrize(
    ("field", "value"),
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
    foreign = w2_context(objective).model_copy(update={field: value})
    with pytest.raises(ForeignScopeError, match=field):
        _propose(objective, context=foreign)


def _w1_context(objective: Any, **over: str) -> AgentDesignContext:
    return AgentDesignContext(
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        objective_id=objective.objective_id,
        search_run_id="run-1",
        task_class=objective.task_class,
        correlation_id="c",
        trace_id="t",
    ).model_copy(update=over)


def test_w1_matching_context_is_accepted() -> None:
    baseline = seed_baseline_profile(InMemoryProfileVersionStore())
    objective = sample_w1_objective(baseline=baseline)
    draft = RuleBasedVariantStrategy().propose(
        objective=objective,
        search_run_id="run-1",
        baseline=baseline,
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        context=_w1_context(objective),
    )
    assert draft is not None
    assert (draft.tenant_id, draft.workspace_id) == (objective.tenant_id, objective.workspace_id)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tenant_id", "tenant-b"),
        ("workspace_id", "ws-b"),
        ("objective_id", "obj-other"),
        ("search_run_id", "run-other"),
        ("task_class", "other-class"),
    ],
)
def test_w1_foreign_context_is_refused(field: str, value: str) -> None:
    baseline = seed_baseline_profile(InMemoryProfileVersionStore())
    objective = sample_w1_objective(baseline=baseline)
    with pytest.raises(ForeignScopeError, match=field):
        RuleBasedVariantStrategy().propose(
            objective=objective,
            search_run_id="run-1",
            baseline=baseline,
            baseline_merge_strategy=MergeStrategy.LAST_WINS,
            context=_w1_context(objective, **{field: value}),
        )


def test_context_model_is_frozen_closed_and_non_blank() -> None:
    ctx = w2_context(w2_objective(InMemoryProfileVersionStore()))
    with pytest.raises(ValidationError):
        ctx.tenant_id = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ctx.model_validate({**ctx.model_dump(), "tenant_id": "  "})
    with pytest.raises(ValidationError):
        AgentDesignContext(**{**ctx.model_dump(), "extra_scope": "x"})


# --- end to end through the W2 search ---


class _SpyStrategy:
    def __init__(self) -> None:
        self.contexts: list[AgentDesignContext] = []
        self._inner = RuleBasedW2VariantStrategy()

    def propose(self, **kwargs: Any) -> tuple[Any, ...]:
        self.contexts.append(kwargs["context"])
        return self._inner.propose(**kwargs)


def test_w2_search_passes_a_context_built_from_the_admission_scope(tmp_path: Path) -> None:
    lab = _lab(tmp_path, _Port())
    spy = _SpyStrategy()
    lab.controller._strategy = spy  # noqa: SLF001
    result = _run(lab)
    assert result.status == "completed"
    (ctx,) = spy.contexts
    assert (ctx.tenant_id, ctx.workspace_id) == ("tenant-a", "ws-a")
    assert ctx.objective_id == lab.objective.objective_id
    assert ctx.search_run_id == result.search_run_id


def test_w2_search_foreign_scope_never_reaches_the_strategy(tmp_path: Path) -> None:
    port = _Port()
    lab = _lab(tmp_path, port, admission=AdasAdmissionContext(tenant_id="tenant-b", workspace_id="ws-a"))
    spy = _SpyStrategy()
    lab.controller._strategy = spy  # noqa: SLF001
    result = _run(lab)
    assert result.detail == "scope_mismatch"
    assert spy.contexts == []
    assert port.requests == []


def test_w2_search_strategy_refusal_fails_the_search_without_dispatch(tmp_path: Path) -> None:
    class _Foreign:
        def propose(self, **kwargs: Any) -> tuple[Any, ...]:
            foreign = kwargs["context"].model_copy(update={"tenant_id": "tenant-b"})
            return RuleBasedW2VariantStrategy().propose(**{**kwargs, "context": foreign})

    port = _Port()
    lab = _lab(tmp_path, port)
    lab.controller._strategy = _Foreign()  # noqa: SLF001
    result = _run(lab)
    assert result.status == "failed"
    assert result.stop_reason == "search_stage_failed"
    assert result.detail == "ForeignScopeError"
    assert len(port.requests) == 1  # the baseline only


# --- rule-based only (W2D-3) ---


def test_strategies_conform_to_the_protocol_and_are_deterministic() -> None:
    proto = inspect.signature(AgentDesignStrategy.propose).parameters
    impl = inspect.signature(RuleBasedVariantStrategy.propose).parameters
    assert set(proto) - {"self"} <= set(impl)
    assert all(impl[name].kind is proto[name].kind for name in proto)
    objective = w2_objective(InMemoryProfileVersionStore())
    first = _changes(_propose(objective))
    assert first == _changes(_propose(objective))
    assert {d.generated_by for d in _propose(objective)} == {"rule_based_variant"}


def test_experience_path_refuses_a_foreign_scope_before_any_memory_read() -> None:
    from intergrax.runtime.adaptive.agent_design_search.experience_strategy import propose_w2_with_experience

    class _Recaller:
        calls = 0

        def recall(self, identity: Any, query: Any) -> Any:
            type(self).calls += 1
            raise AssertionError("memory must not be read")

    objective = w2_objective(InMemoryProfileVersionStore())
    foreign = w2_context(objective).model_copy(update={"tenant_id": "tenant-b"})
    with pytest.raises(ForeignScopeError, match="tenant_id"):
        propose_w2_with_experience(
            memory=_Recaller(),
            identity=None,  # type: ignore[arg-type]
            objective=objective,
            search_run_id="run-w2",
            baseline_merge_strategy=MergeStrategy.LAST_WINS,
            baseline_max_parallel_nodes=None,
            reference_time=datetime.now(UTC),
            context=foreign,
        )
    assert _Recaller.calls == 0
