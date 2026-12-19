# © Artur Czarnecki. All rights reserved.

"""AHE-W5-01 hard aggregate limits: guard decisions and the policy/controller hooks."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import (
    AdasContinuationGate,
    AdasValueAssumptions,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import SearchSelectionOutcome
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasAggregateUsage,
    AdasBudgetRefusal,
    AdasExperimentBudgetGuard,
    AdasExperimentLimits,
    AdasExperimentScope,
    experiment_limits_from_aggregate,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController
from intergrax.runtime.adaptive.agent_design_search.search_policy import (
    AgentDesignSearchPolicy,
    SearchAdmissionOutcome,
)
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import (
    FinalResponseLabRootPort,
    _lab_search,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = AdasExperimentScope("tenant-a", "ws-a", "scope/lab")


class StubAccounting:
    def __init__(self, usage: AdasAggregateUsage) -> None:
        self.usage = usage
        self.reads: list[AdasExperimentScope] = []

    def read_usage(self, scope: AdasExperimentScope) -> AdasAggregateUsage:
        self.reads.append(scope)
        return self.usage


class FailingAccounting:
    def read_usage(self, scope: AdasExperimentScope) -> AdasAggregateUsage:
        raise RuntimeError("owner down")


class FollowingAccounting:
    """Reports what the lab root port actually executed, plus consumption of earlier searches."""

    def __init__(self, port: FinalResponseLabRootPort, *, prior_executions: int = 0) -> None:
        self._port = port
        self._prior = prior_executions

    def read_usage(self, scope: AdasExperimentScope) -> AdasAggregateUsage:
        count = len(self._port.execution_ids)
        return AdasAggregateUsage(self._prior + count, 10.0 * count, 0.01 * count)


def _limits(**changes: object) -> AdasExperimentLimits:
    limits = AdasExperimentLimits(
        max_executions=4,
        token_allowance=1_000.0,
        monetary_allowance=5.0,
        deadline_at=NOW + timedelta(minutes=10),
    )
    return replace(limits, **changes)


def _guard(usage: AdasAggregateUsage, **changes: object) -> AdasExperimentBudgetGuard:
    return AdasExperimentBudgetGuard(SCOPE, _limits(**changes), StubAccounting(usage))


def test_guard_admits_and_reports_remaining_room() -> None:
    verdict = _guard(AdasAggregateUsage(1, 100.0, 1.0)).check(requested=SCOPE, now=NOW)
    assert verdict.admitted
    assert verdict.remaining is not None
    assert (verdict.remaining.executions, verdict.remaining.tokens) == (3, 900.0)
    assert (verdict.remaining.monetary, verdict.remaining.seconds) == (4.0, 600.0)


@pytest.mark.parametrize(
    ("usage", "refusal"),
    [
        (AdasAggregateUsage(4, 0.0, 0.0), AdasBudgetRefusal.EXECUTIONS_EXHAUSTED),
        (AdasAggregateUsage(0, 1_000.0, 0.0), AdasBudgetRefusal.TOKENS_EXHAUSTED),
        (AdasAggregateUsage(0, 0.0, 5.0), AdasBudgetRefusal.COST_EXHAUSTED),
        (AdasAggregateUsage(None, 0.0, 0.0), AdasBudgetRefusal.ACCOUNTING_UNKNOWN),
        (AdasAggregateUsage(0, None, 0.0), AdasBudgetRefusal.ACCOUNTING_UNKNOWN),
        (AdasAggregateUsage(0, 0.0, None), AdasBudgetRefusal.ACCOUNTING_UNKNOWN),
        (AdasAggregateUsage(0, float("nan"), 0.0), AdasBudgetRefusal.ACCOUNTING_UNKNOWN),
        (AdasAggregateUsage(0, 0.0, -1.0), AdasBudgetRefusal.ACCOUNTING_UNKNOWN),
    ],
)
def test_guard_refuses_exhausted_or_unknown_usage(usage: AdasAggregateUsage, refusal: AdasBudgetRefusal) -> None:
    verdict = _guard(usage).check(requested=SCOPE, now=NOW)
    assert verdict.refusal is refusal
    assert not verdict.admitted


def test_guard_refuses_deadline_stale_and_missing_accounting() -> None:
    fresh = AdasAggregateUsage(0, 0.0, 0.0)
    expired = _guard(fresh, deadline_at=NOW).check(requested=SCOPE, now=NOW)
    stale = _guard(fresh).check(requested=SCOPE, now=NOW, local_executions=1)
    missing = AdasExperimentBudgetGuard(SCOPE, _limits(), None).check(requested=SCOPE, now=NOW)
    failing = AdasExperimentBudgetGuard(SCOPE, _limits(), FailingAccounting()).check(requested=SCOPE, now=NOW)
    assert expired.refusal is AdasBudgetRefusal.DEADLINE_EXCEEDED
    assert stale.refusal is AdasBudgetRefusal.ACCOUNTING_STALE
    assert missing.refusal is AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE
    assert failing.refusal is AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE


@pytest.mark.parametrize(
    "foreign",
    [
        replace(SCOPE, tenant_id="tenant-b"),
        replace(SCOPE, workspace_id="ws-b"),
        replace(SCOPE, accepted_scope_ref="scope/other"),
    ],
)
def test_guard_does_not_read_accounting_for_a_foreign_scope(foreign: AdasExperimentScope) -> None:
    accounting = StubAccounting(AdasAggregateUsage(0, 0.0, 0.0))
    verdict = AdasExperimentBudgetGuard(SCOPE, _limits(), accounting).check(requested=foreign, now=NOW)
    assert verdict.refusal is AdasBudgetRefusal.SCOPE_MISMATCH
    assert accounting.reads == []


@pytest.mark.parametrize(
    "changes",
    [
        {"max_executions": -1},
        {"token_allowance": float("inf")},
        {"monetary_allowance": -1.0},
        {"deadline_at": datetime(2026, 1, 1)},
    ],
)
def test_limits_reject_unbounded_values(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _limits(**changes)


def _guarded_policy(
    policy: AgentDesignSearchPolicy, accounting: object, **changes: object
) -> AdasExperimentBudgetGuard:
    limits = replace(experiment_limits_from_aggregate(policy.objective.aggregate_limits), **changes)
    guard = AdasExperimentBudgetGuard(AdasExperimentScope.from_envelope(policy.objective.envelope), limits, accounting)
    policy.aggregate_guard = guard
    return guard


def test_policy_clamps_admitted_budget_to_aggregate_room() -> None:
    _, _, policy, _ = _lab_search(FinalResponseLabRootPort())
    _guarded_policy(policy, StubAccounting(AdasAggregateUsage(0, 700.0, 0.0)), token_allowance=1_000.0)
    outcome, stop = policy.admit_search_root(search_run_id="run-w5")
    assert (outcome, stop) == (SearchAdmissionOutcome.ADMITTED, None)
    assert policy.admitted_run_budget.max_total_tokens == 300
    wall = policy.admitted_run_budget.max_wall_time_seconds
    assert wall is not None and 0 < wall <= 3600


@pytest.mark.parametrize(
    ("accounting", "outcome", "detail"),
    [
        (None, SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING, "aggregate_accounting_unavailable"),
        (
            StubAccounting(AdasAggregateUsage(0, 0.0, None)),
            SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING,
            "aggregate_accounting_unknown",
        ),
        (
            StubAccounting(AdasAggregateUsage(0, 0.0, 100.0)),
            SearchAdmissionOutcome.REJECTED_BUDGET,
            "aggregate_cost_exhausted",
        ),
    ],
)
def test_policy_refuses_through_the_guard(accounting: object, outcome: SearchAdmissionOutcome, detail: str) -> None:
    _, _, policy, _ = _lab_search(FinalResponseLabRootPort())
    _guarded_policy(policy, accounting)
    admitted, stop = policy.admit_search_root(search_run_id="run-w5")
    assert admitted is outcome
    assert stop is not None and stop.detail == detail


@pytest.mark.asyncio
async def test_controller_never_dispatches_past_the_cross_search_execution_limit() -> None:
    port = FinalResponseLabRootPort()
    controller, objective, policy, _ = _lab_search(port)
    _guarded_policy(policy, FollowingAccounting(port, prior_executions=1), max_executions=2)
    result = await controller.run(objective)
    assert len(port.execution_ids) == 1
    assert result.status == "failed"
    assert result.candidate_execution_ref is None


def _gated(
    controller: AgentDesignSearchController, policy: AgentDesignSearchPolicy, port: FinalResponseLabRootPort, **changes
) -> None:
    guard = _guarded_policy(policy, FollowingAccounting(port))
    assumptions = AdasValueAssumptions(
        prior_success_probability=0.5,
        prior_gain=0.2,
        prior_weight=2.0,
        min_expected_improvement=0.01,
        max_consecutive_invalid=2,
    )
    controller._continuation_gate = AdasContinuationGate(guard, replace(assumptions, **changes))


@pytest.mark.asyncio
async def test_controller_with_justified_continuation_runs_the_candidate() -> None:
    port = FinalResponseLabRootPort()
    controller, objective, policy, _ = _lab_search(port)
    _gated(controller, policy, port)
    result = await controller.run(objective)
    assert result.status == "completed"
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert len(port.execution_ids) == 2


@pytest.mark.asyncio
async def test_controller_stops_early_without_dispatching_the_candidate() -> None:
    port = FinalResponseLabRootPort()
    controller, objective, policy, _ = _lab_search(port)
    _gated(controller, policy, port, min_expected_improvement=0.5)
    result = await controller.run(objective)
    assert len(port.execution_ids) == 1
    assert result.status == "completed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.candidate_execution_ref is None
    assert result.resource_accounting.root_executions_consumed == 1
    assert result.structured_stop_reason is not None
    assert result.structured_stop_reason.detail == "early_stop_insufficient_expected_improvement"
