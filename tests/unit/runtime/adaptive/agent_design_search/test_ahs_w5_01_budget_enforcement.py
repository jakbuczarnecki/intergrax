# © Artur Czarnecki. All rights reserved.

"""AHS-W5-01: search-wide budget enforcement through the existing accounting authority.

Each test witnesses one acceptance clause. The accounting authority is the existing durable
accounting; the envelope declared here holds no budget of its own.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasAggregateUsage,
    AdasBudgetRefusal,
    AdasExperimentLimits,
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import OwnerAggregateAccountingAdapter
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasAdmissionContext
from intergrax.runtime.adaptive.agent_design_search.search_envelope import (
    AdasPriceCostBound,
    AdasSearchEnvelope,
    build_search_budget_report,
    rederive_totals,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    AdasAccountingError,
    AdasAccountingRefused,
    SQLiteAdasAggregateAccounting,
)
from intergrax.runtime.adaptive.agent_design_search.trials import AdasTrialStopped, W2TrialRunner
from intergrax.runtime.execution.budget.aggregate_accounting import (
    ConsumptionKind,
    ExecutionAggregateAccounting,
    ModelPrice,
    ModelUsage,
    StaticPriceSource,
)

from .cost_bound import fixture_cost_bound
from .test_ahs_w2_03_probing import (
    NODES,
    WIDTHS,
    _go,
    _Port,
    _request,
    _Runner,
    _search,
    _Trace,
    _TracedLedger,
    _TrackedAccounting,
)

_ALLOWANCE_TOKENS = 400.0
_ALLOWANCE_COST = 40.0
_ARM_TOKENS = 100.0
_ARM_COST = 10.0


def _make(
    tmp_path: Path,
    width: int,
    *,
    max_executions: int = 4,
    max_candidates: int | None = None,
    port: _Port | None = None,
    clock: Callable[[], datetime] | None = None,
    cost_bound: Any = "fixture",
    deadline: datetime | None = None,
) -> _Runner:
    trace = _Trace()
    port = port or _Port(trace)
    port.trace = trace
    accounting = _TrackedAccounting(tmp_path / "accounting.db", trace)
    cancelled = [False]
    scope = AdasExperimentScope("tenant-a", "ws-a", "scope-w5")
    options: dict[str, Any] = {} if clock is None else {"clock": clock}
    runner = W2TrialRunner(
        bridge=AdasExperimentBridge(port),
        ledger=_TracedLedger(trace),
        accounting=accounting,
        scope=scope,
        limits=AdasExperimentLimits(
            max_executions=max_executions,
            token_allowance=_ALLOWANCE_TOKENS,
            monetary_allowance=_ALLOWANCE_COST,
            deadline_at=deadline or datetime.now(UTC) + timedelta(hours=1),
        ),
        width=width,
        cost_bound=fixture_cost_bound() if cost_bound == "fixture" else cost_bound,
        cancelled=lambda: cancelled[0],
        max_candidates=max_candidates,
        **options,
    )
    runner.open()
    return _Runner(runner, port, accounting, trace, cancelled)


def _arms(count: int, *, nodes: int = 1, first: int = 0) -> list[AdasRootExecutionRequest]:
    return [_request(f"arm-{first + index}", nodes) for index in range(count)]


def _run(probe: _Runner, requests: list[AdasRootExecutionRequest]) -> tuple[AdasRootExecutionOutcome, ...]:
    return asyncio.run(probe.runner.run(requests))


def _foreign_reservation(probe: _Runner, *, tokens: float, monetary: float) -> None:
    """Another consumer of the same scope (for instance a proposal model call) holds part of the envelope."""
    probe.accounting.reserve(
        probe.runner.scope, "foreign-call", tokens=tokens, monetary=monetary, now=datetime.now(UTC)
    )


# -------------------------------------------------- the next arm must fit, nothing is burned


@pytest.mark.parametrize("nodes", NODES)
def test_batch_that_exceeds_the_execution_envelope_dispatches_nothing_and_keeps_its_slots(
    tmp_path: Path, nodes: int
) -> None:
    probe = _make(tmp_path, 2)
    _run(probe, _arms(3, nodes=nodes))
    assert probe.accounting.read_usage(probe.runner.scope).executions == 3

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(2, nodes=nodes, first=3))

    assert stopped.value.reason == "admission_rejected_budget"
    assert stopped.value.detail == "aggregate_executions_exhausted"
    assert len(probe.port.requests) == 3
    # The refused batch took no execution slot: the one slot left is still admitted.
    assert probe.accounting.read_usage(probe.runner.scope).executions == 3
    assert len(_run(probe, _arms(1, nodes=nodes, first=5))) == 1
    assert len(probe.port.requests) == 4


def test_batch_that_exceeds_the_token_envelope_dispatches_nothing_and_keeps_its_slots(tmp_path: Path) -> None:
    probe = _make(tmp_path, 2)
    _foreign_reservation(probe, tokens=250.0, monetary=0.0)

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(2))

    assert (stopped.value.reason, stopped.value.detail) == ("admission_rejected_budget", "aggregate_tokens_exhausted")
    assert probe.port.requests == []
    assert probe.accounting.reserved_ids == ["foreign-call"]
    assert probe.accounting.read_usage(probe.runner.scope) == AdasAggregateUsage(1, 250.0, 0.0)
    assert len(_run(probe, _arms(1, first=2))) == 1


def test_batch_that_exceeds_the_cost_envelope_dispatches_nothing_and_keeps_its_slots(tmp_path: Path) -> None:
    probe = _make(tmp_path, 2)
    _foreign_reservation(probe, tokens=0.0, monetary=25.0)

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(2))

    assert (stopped.value.reason, stopped.value.detail) == ("admission_rejected_budget", "aggregate_cost_exhausted")
    assert probe.port.requests == []
    assert probe.accounting.read_usage(probe.runner.scope) == AdasAggregateUsage(1, 0.0, 25.0)
    assert len(_run(probe, _arms(1, first=2))) == 1


def test_refusal_is_kept_as_evidence_next_to_the_records(tmp_path: Path) -> None:
    probe = _make(tmp_path, 2)
    _run(probe, _arms(3))
    with pytest.raises(AdasTrialStopped):
        _run(probe, _arms(2, first=3))

    report = probe.runner.budget_report()

    (stop,) = report.stops
    assert (stop.reason, stop.detail, stop.refused_labels) == (
        "admission_rejected_budget",
        "aggregate_executions_exhausted",
        ("arm-3", "arm-4"),
    )
    assert report.totals is not None and report.totals.executions == 3
    assert "executions" not in report.exceeded


def test_expired_deadline_refusal_is_kept_as_evidence(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    calls: list[int] = []

    def clock() -> datetime:
        calls.append(1)
        return now if len(calls) == 1 else now + timedelta(hours=2)

    probe = _make(tmp_path, 1, clock=clock)
    _run(probe, _arms(1))

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(1, first=1))

    assert stopped.value.reason == "admission_rejected_deadline"
    assert len(probe.port.requests) == 1
    assert [item.reason for item in probe.runner.stops] == ["admission_rejected_deadline"]


def test_unknown_accounting_blocks_admission_instead_of_reading_as_zero(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1)
    probe.runner.scope = AdasExperimentScope("tenant-a", "ws-a", "never-opened")

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(1))

    assert stopped.value.reason == "admission_rejected_unknown_accounting"
    assert probe.port.requests == []


class _UnreadableAccounting(_TrackedAccounting):
    def read_usage(self, scope: AdasExperimentScope) -> AdasAggregateUsage:
        raise OSError("accounting store unavailable")


def test_unreadable_accounting_blocks_admission(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1)
    broken = _UnreadableAccounting(tmp_path / "accounting.db", probe.trace)
    probe.runner.accounting = broken

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(1))

    assert stopped.value.reason == "admission_rejected_unknown_accounting"
    assert probe.port.requests == []


# -------------------------------------------------- hard aggregate limit, including in flight


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_reservations_plus_consumption_never_exceed_the_envelope_while_arms_are_in_flight(
    tmp_path: Path, width: int, nodes: int
) -> None:
    samples: list[tuple[AdasAggregateUsage, int]] = []
    holder: dict[str, _Runner] = {}

    def sample(_: AdasRootExecutionRequest) -> None:
        probe = holder["probe"]
        records = probe.accounting.read_records(probe.runner.scope) or ()
        samples.append((probe.accounting.read_usage(probe.runner.scope), sum(1 for r in records if not r.settled)))

    probe = _make(tmp_path, width, port=_Port(_Trace(), on_dispatch=sample))
    holder["probe"] = probe

    _run(probe, _arms(4, nodes=nodes))

    assert len(samples) == 4
    for usage, in_flight in samples:
        assert usage.tokens is not None and usage.monetary is not None and usage.executions is not None
        assert usage.tokens <= _ALLOWANCE_TOKENS
        assert usage.monetary <= _ALLOWANCE_COST
        assert usage.executions <= 4
        assert 1 <= in_flight <= width
    # Arms in flight are charged at their reservation, not at zero.
    assert max(usage.tokens or 0.0 for usage, _ in samples) >= width * _ARM_TOKENS
    report = probe.runner.budget_report()
    assert report.charged_tokens is not None and report.charged_tokens <= _ALLOWANCE_TOKENS
    assert report.exceeded == ()


def test_fifth_arm_is_refused_when_the_envelope_is_fully_charged(tmp_path: Path) -> None:
    probe = _make(tmp_path, 2, max_executions=4)
    _run(probe, _arms(4))

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(1, first=4))

    assert stopped.value.reason == "admission_rejected_budget"
    assert len(probe.port.requests) == 4


class _OvershootPort(_Port):
    """Every arm reports more tokens than its grant allowed."""

    def __init__(self, trace: _Trace, tokens: float) -> None:
        super().__init__(trace)
        self.tokens = tokens

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        return replace(outcome, tokens_consumed=self.tokens)


def test_overshoot_is_recorded_reported_and_blocks_further_admission(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1, port=_OvershootPort(_Trace(), 450.0))

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(1))
    assert stopped.value.reason == "accounting_incomplete"
    with pytest.raises(AdasTrialStopped):
        _run(probe, _arms(1, first=1))

    report = probe.runner.budget_report()
    # The evidence is not clipped to the limit: the arm consumed 450 of 400.
    assert report.totals is not None and report.totals.consumed_tokens == 450.0
    assert report.exceeded == ("tokens",)
    assert len(probe.port.requests) == 1


# -------------------------------------------------- execution and candidate counts


@pytest.mark.parametrize("width", WIDTHS)
def test_candidate_count_is_enforced_before_reservation(tmp_path: Path, width: int) -> None:
    probe = _make(tmp_path, width, max_candidates=2)
    _run(probe, [_request("baseline", 1)])
    _run(probe, _arms(2))

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(1, first=2))

    assert stopped.value.reason == "admission_rejected_candidates"
    assert len(probe.port.requests) == 3
    # Refused before any reservation: the execution slot is still free.
    assert probe.accounting.read_usage(probe.runner.scope).executions == 3
    assert probe.runner.candidates_admitted == 2


def test_a_batch_that_would_cross_the_candidate_limit_is_refused_whole(tmp_path: Path) -> None:
    probe = _make(tmp_path, 2, max_candidates=2)
    _run(probe, [_request("baseline", 1)])
    _run(probe, _arms(1))

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(2, first=1))

    assert stopped.value.reason == "admission_rejected_candidates"
    assert len(probe.port.requests) == 2
    assert len(_run(probe, _arms(1, first=3))) == 1


def test_the_baseline_is_not_a_candidate(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1, max_candidates=1)

    _run(probe, [_request("baseline", 1)])
    assert probe.runner.candidates_admitted == 0
    _run(probe, _arms(1))

    assert probe.runner.candidates_admitted == 1


def test_execution_count_is_enforced_like_the_other_limits(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1, max_executions=2)
    _run(probe, _arms(2))

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(1, first=2))

    assert stopped.value.detail == "aggregate_executions_exhausted"
    assert len(probe.port.requests) == 2


@pytest.mark.parametrize("candidates", [1, 2, 3])
def test_search_never_admits_more_candidates_than_the_objective_declares(tmp_path: Path, candidates: int) -> None:
    search = _search(tmp_path, 2, 1, limits={"max_candidates": candidates})

    result = _go(search)

    report = search.controller.budget_report(result.search_run_id)
    assert report is not None
    assert report.envelope.candidates == candidates
    assert report.envelope.candidates is not None
    assert report.candidates_admitted is not None and report.candidates_admitted <= report.envelope.candidates
    assert report.exceeded == ()


# -------------------------------------------------- declaration and report


def test_envelope_declares_every_dimension_from_the_authorized_objective(tmp_path: Path) -> None:
    search = _search(tmp_path, 2, 1)

    result = _go(search)

    report = search.controller.budget_report(result.search_run_id)
    assert report is not None
    limits = search.objective.aggregate_limits
    assert report.envelope == AdasSearchEnvelope(
        tokens=limits.aggregate_token_allowance,
        cost=limits.aggregate_monetary_allowance,
        deadline_at=limits.deadline_at,
        parallelism=limits.max_parallel_trials,
        executions=limits.max_root_executions,
        candidates=limits.max_candidates,
    )
    assert report.peak_parallelism == 2 == search.port.peak


@pytest.mark.parametrize("width", WIDTHS)
def test_report_shows_envelope_reserved_and_consumed_and_rederives_from_canonical_records(
    tmp_path: Path, width: int
) -> None:
    search = _search(tmp_path, width, 2)

    result = _go(search)
    report = search.controller.budget_report(result.search_run_id)

    assert report is not None and report.totals is not None
    assert result.status == "completed"
    assert report.totals.executions == result.resource_accounting.root_executions_consumed == 4
    assert report.totals.consumed_tokens == result.resource_accounting.tokens_consumed == 40.0
    assert report.totals.consumed_monetary == result.resource_accounting.monetary_consumed == 0.0
    assert (report.totals.reserved_tokens, report.totals.in_flight, report.totals.unknown_arms) == (0.0, 0, 0)
    assert report.charged_tokens == 40.0
    assert report.consistent
    # A reopened store re-derives the same totals from the durable records alone.
    with SQLiteAdasAggregateAccounting(tmp_path / "accounting.db") as reopened:
        scope = AdasExperimentScope.from_envelope(search.objective.envelope)
        records = reopened.read_records(scope)
        assert records is not None and len(records) == 4
        assert rederive_totals(records) == report.totals
        assert reopened.read_limits(scope) == report.envelope.accounting_limits


def test_report_shows_reserved_amounts_of_a_stopped_search(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1)
    _foreign_reservation(probe, tokens=250.0, monetary=5.0)

    report = probe.runner.budget_report()

    assert report.totals is not None
    assert (report.totals.reserved_tokens, report.totals.reserved_monetary) == (250.0, 5.0)
    assert report.totals.consumed_tokens == 0.0
    assert report.charged_tokens == 250.0


def test_unknown_consumption_is_reported_as_unknown_never_zero(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1, port=_Port(_Trace(), unknown_first_candidate=True))
    _run(probe, [_request("baseline", 1)])

    with pytest.raises(AdasTrialStopped):
        _run(probe, _arms(1))
    with pytest.raises(AdasTrialStopped):
        _run(probe, _arms(1, first=1))

    report = probe.runner.budget_report()
    assert report.totals is not None
    assert report.totals.consumed_tokens is None
    assert report.totals.unknown_arms == 1
    assert report.charged_tokens is None
    assert not report.consistent
    assert len(probe.port.requests) == 2


class _OpaqueAccounting:
    """An accounting authority that offers no record view; it implements the reserving port only."""

    def __init__(self, inner: SQLiteAdasAggregateAccounting) -> None:
        self._inner = inner

    def open_scope(self, scope: AdasExperimentScope, limits: AdasExperimentLimits) -> None:
        self._inner.open_scope(scope, limits)

    def reserve(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
    ) -> None:
        self._inner.reserve(scope, execution_id, tokens=tokens, monetary=monetary, now=now)

    def settle(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float | None,
        monetary: float | None,
    ) -> None:
        self._inner.settle(scope, execution_id, tokens=tokens, monetary=monetary)

    def read_usage(self, scope: AdasExperimentScope) -> AdasAggregateUsage:
        return self._inner.read_usage(scope)


def test_report_without_a_record_view_leaves_amounts_unknown(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1)
    probe.runner.accounting = _OpaqueAccounting(probe.accounting)
    _run(probe, _arms(1))

    report = probe.runner.budget_report()

    assert report.totals is None
    assert report.charged_tokens is None
    assert not report.consistent
    assert not report.records_available


@pytest.mark.parametrize(
    "bad",
    [
        {"tokens": float("nan")},
        {"cost": -1.0},
        {"parallelism": 0},
        {"executions": 0},
        {"candidates": -1},
    ],
)
def test_envelope_refuses_an_invalid_declaration(bad: dict[str, Any]) -> None:
    values: dict[str, Any] = {
        "tokens": 1.0,
        "cost": 1.0,
        "deadline_at": datetime.now(UTC),
        "parallelism": 1,
        "executions": 1,
        "candidates": 0,
    }
    with pytest.raises(ValueError):
        AdasSearchEnvelope(**{**values, **bad})


def test_envelope_refuses_a_naive_deadline() -> None:
    with pytest.raises(ValueError):
        AdasSearchEnvelope(1.0, 1.0, datetime.now(), 1, 1, 0)


def test_runner_declares_its_envelope_with_every_dimension(tmp_path: Path) -> None:
    probe = _make(tmp_path, 2, max_executions=4, max_candidates=3)

    envelope = probe.runner.search_envelope

    assert (envelope.tokens, envelope.cost, envelope.parallelism, envelope.executions, envelope.candidates) == (
        _ALLOWANCE_TOKENS,
        _ALLOWANCE_COST,
        2,
        4,
        3,
    )
    assert probe.runner.envelope.tokens == _ARM_TOKENS
    assert probe.runner.envelope.monetary == _ARM_COST


# -------------------------------------------------- the cost is a hard limit through the arm grant


def test_arm_grant_is_clamped_so_its_worst_case_cost_fits_its_cost_share(tmp_path: Path) -> None:
    # 0.2 per token: the token share (100) could cost 20, the cost share is 10, so the grant is 50.
    probe = _make(tmp_path, 2, cost_bound=fixture_cost_bound(200.0))

    _run(probe, _arms(4))

    grants = [item.admitted_run_budget.max_total_tokens for item in probe.port.requests]
    assert grants == [50, 50, 50, 50]
    assert probe.runner.envelope.tokens == 50.0
    records = probe.accounting.read_records(probe.runner.scope) or ()
    assert [item.reserved_tokens for item in records] == [50.0] * 4
    assert sum(item.reserved_tokens * 0.2 for item in records) <= _ALLOWANCE_COST + 1e-9
    assert all((grant or 0) * 0.2 <= _ARM_COST + 1e-9 for grant in grants)


def test_in_flight_worst_case_cost_never_exceeds_the_cost_envelope(tmp_path: Path) -> None:
    worst: list[float] = []
    holder: dict[str, _Runner] = {}

    def sample(request: AdasRootExecutionRequest) -> None:
        probe = holder["probe"]
        records = probe.accounting.read_records(probe.runner.scope) or ()
        grant = request.admitted_run_budget.max_total_tokens or 0
        # An arm in flight may cost up to its full grant: that must already be reserved for it.
        assert all(grant * 0.2 <= (r.reserved_monetary or 0.0) + 1e-9 for r in records if not r.settled)
        worst.append(sum((r.actual_monetary or 0.0) if r.settled else (r.reserved_monetary or 0.0) for r in records))

    probe = _make(tmp_path, 2, cost_bound=fixture_cost_bound(200.0), port=_Port(_Trace(), on_dispatch=sample))
    holder["probe"] = probe

    _run(probe, _arms(4))

    assert len(worst) == 4
    assert max(worst) <= _ALLOWANCE_COST + 1e-9


@pytest.mark.parametrize("bound", ["none", "unpriced", "no_routes"])
def test_unknown_price_blocks_admission_and_is_never_treated_as_free(tmp_path: Path, bound: str) -> None:
    unknown: dict[str, Any] = {
        "none": None,
        "unpriced": AdasPriceCostBound(StaticPriceSource({}), (("", "unpriced-route"),)),
        "no_routes": AdasPriceCostBound(StaticPriceSource({}), ()),
    }
    probe = _make(tmp_path, 1, cost_bound=unknown[bound])

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(1))

    assert stopped.value.reason == "admission_rejected_unknown_accounting"
    assert probe.port.requests == []
    assert probe.accounting.read_usage(probe.runner.scope).executions == 0
    assert [item.reason for item in probe.runner.stops] == ["admission_rejected_unknown_accounting"]


def test_cost_bound_is_the_highest_known_rate_of_every_route_and_unknown_when_any_is_unpriced() -> None:
    prices = StaticPriceSource(
        {"a": ModelPrice("test-fixture-price", 1.0, 3.0), "b": ModelPrice("test-fixture-price", 5.0, 2.0)}
    )

    assert AdasPriceCostBound(prices, (("", "a"), ("", "b"))).max_cost_per_token() == 0.005
    assert AdasPriceCostBound(prices, (("", "a"), ("", "missing"))).max_cost_per_token() is None


# -------------------------------------------------- the candidate limit is durable


def test_candidate_limit_lives_in_the_accounting_authority_and_survives_a_restart(tmp_path: Path) -> None:
    db = tmp_path / "candidates.db"
    scope = AdasExperimentScope("tenant-a", "ws-a", "scope-durable")
    now = datetime.now(UTC)
    limits = AdasExperimentLimits(4, 400.0, 40.0, now + timedelta(hours=1))
    with SQLiteAdasAggregateAccounting(db) as first:
        first.open_scope(scope, limits)
        first.bind_candidate_limit(scope, 2)
        for name in ("c1", "c2"):
            first.reserve_candidate(scope, name, tokens=10.0, monetary=1.0, now=now)

    with SQLiteAdasAggregateAccounting(db) as second:
        second.open_scope(scope, limits)
        assert second.read_candidates(scope) == 2
        with pytest.raises(AdasAccountingRefused) as refused:
            second.reserve_candidate(scope, "c3", tokens=10.0, monetary=1.0, now=now)
        assert refused.value.refusal is AdasBudgetRefusal.CANDIDATES_EXHAUSTED
        assert second.read_usage(scope).executions == 2
        with pytest.raises(AdasAccountingError):
            second.bind_candidate_limit(scope, 3)
        # The baseline is reserved without a candidate slot.
        second.reserve(scope, "baseline", tokens=10.0, monetary=1.0, now=now)
        assert second.read_candidates(scope) == 2


def test_a_second_runner_cannot_reset_the_candidate_limit(tmp_path: Path) -> None:
    deadline = datetime.now(UTC) + timedelta(hours=1)
    first = _make(tmp_path, 1, max_candidates=2, deadline=deadline)
    _run(first, _arms(2))
    first.accounting.close()

    second = _make(tmp_path, 1, max_candidates=2, deadline=deadline)
    assert second.runner.candidates_admitted == 0
    with pytest.raises(AdasTrialStopped) as stopped:
        _run(second, _arms(1, first=2))

    assert stopped.value.reason == "admission_rejected_candidates"
    assert second.port.requests == []
    assert second.accounting.read_candidates(second.runner.scope) == 2
    assert second.runner.budget_report().candidates_admitted == 2


def test_a_scope_created_before_the_candidate_limit_is_migrated_and_binds_it(tmp_path: Path) -> None:
    import sqlite3

    db = tmp_path / "legacy.db"
    connection = sqlite3.connect(db)
    connection.executescript(
        "CREATE TABLE adas_budget_scopes (tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, "
        "accepted_scope_ref TEXT NOT NULL, max_executions INTEGER NOT NULL, token_allowance REAL NOT NULL, "
        "monetary_allowance REAL NOT NULL, deadline_at TEXT NOT NULL, "
        "PRIMARY KEY (tenant_id, workspace_id, accepted_scope_ref));"
        "CREATE TABLE adas_budget_executions (tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, "
        "accepted_scope_ref TEXT NOT NULL, execution_id TEXT NOT NULL, reserved_tokens REAL NOT NULL, "
        "reserved_monetary REAL NOT NULL, settled INTEGER NOT NULL DEFAULT 0, actual_tokens REAL, "
        "actual_monetary REAL, PRIMARY KEY (tenant_id, workspace_id, accepted_scope_ref, execution_id));"
    )
    connection.commit()
    connection.close()
    scope = AdasExperimentScope("tenant-a", "ws-a", "scope-legacy")
    now = datetime.now(UTC)
    with SQLiteAdasAggregateAccounting(db) as accounting:
        accounting.open_scope(scope, AdasExperimentLimits(2, 100.0, 10.0, now + timedelta(hours=1)))
        # Bound limit absent: a candidate reservation is unknown accounting, not unlimited.
        with pytest.raises(AdasAccountingRefused) as refused:
            accounting.reserve_candidate(scope, "c0", tokens=1.0, monetary=1.0, now=now)
        assert refused.value.refusal is AdasBudgetRefusal.ACCOUNTING_UNKNOWN
        accounting.bind_candidate_limit(scope, 1)
        accounting.reserve_candidate(scope, "c1", tokens=1.0, monetary=1.0, now=now)
        assert accounting.read_candidates(scope) == 1


def test_a_candidate_limited_search_on_an_accounting_without_the_candidate_port_fails_closed(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1)
    probe.runner.accounting = _OpaqueAccounting(probe.accounting)
    probe.runner.max_candidates = 2

    with pytest.raises(AdasTrialStopped) as stopped:
        probe.runner.open()

    assert stopped.value.reason == "admission_rejected_unknown_accounting"


def test_an_undeclared_candidate_limit_is_reported_as_undeclared(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1)

    assert probe.runner.search_envelope.candidates is None
    assert probe.runner.budget_report().exhausted == ()


# -------------------------------------------------- evidence and consistency


def test_stops_after_dispatch_name_the_dispatched_arms_not_the_refused_ones(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1, port=_Port(_Trace(), unknown_first_candidate=True))
    _run(probe, [_request("baseline", 1)])

    with pytest.raises(AdasTrialStopped):
        _run(probe, _arms(1))

    (stop,) = probe.runner.stops
    assert stop.reason == "accounting_incomplete"
    assert stop.dispatched_labels == ("arm-0",)
    assert stop.refused_labels == ()


def test_a_comparability_stop_is_kept_as_evidence(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1)
    _run(probe, _arms(1))

    with pytest.raises(AdasTrialStopped):
        _run(probe, _arms(1))  # the same label again

    (stop,) = probe.runner.stops
    assert (stop.reason, stop.detail, stop.refused_labels) == ("comparability_mismatch", "arm_identity", ("arm-0",))


def test_records_of_other_consumers_do_not_make_the_report_inconsistent(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1)
    _foreign_reservation(probe, tokens=50.0, monetary=1.0)
    probe.accounting.settle(probe.runner.scope, "foreign-call", tokens=40.0, monetary=0.5)

    _run(probe, _arms(1))
    report = probe.runner.budget_report()

    assert report.totals is not None and report.totals.executions == 2
    assert probe.runner.dispatched == 1
    assert report.consistent


def test_the_report_is_kept_when_the_search_is_refused_for_a_foreign_scope(tmp_path: Path) -> None:
    search = _search(tmp_path, 1, 1)
    # The caller's authoritative scope is another tenant than the objective's.
    search.controller._context = AdasAdmissionContext(tenant_id="tenant-b", workspace_id="ws-a")

    result = _go(search)

    assert result.detail == "scope_mismatch"
    report = search.controller.budget_report(result.search_run_id)
    assert report is not None
    assert not report.records_available


def test_the_report_is_kept_when_the_search_is_cancelled(tmp_path: Path) -> None:
    search = _search(tmp_path, 1, 1)
    search.port.on_dispatch = lambda _request: search.controller.request_cancel()

    result = _go(search)

    assert result.status == "cancelled"
    report = search.controller.budget_report(result.search_run_id)
    assert report is not None and report.totals is not None
    assert report.totals.executions == 1


# -------------------------------------------------- the canonical (owner) accounting has a record view


def test_owner_accounting_exposes_its_canonical_records_to_the_report() -> None:
    prices = StaticPriceSource({"m-test": ModelPrice("test-fixture-price", 1.0, 2.0)})
    adapter = OwnerAggregateAccountingAdapter(ExecutionAggregateAccounting(prices))
    scope = AdasExperimentScope("tenant-a", "ws-a", "scope-owner")
    now = datetime.now(UTC)
    limits = AdasExperimentLimits(4, 100_000.0, 50.0, now + timedelta(hours=1))
    assert adapter.read_records(scope) is None
    adapter.open_scope(scope, limits)
    adapter.reserve(scope, "run:arm-0", tokens=5000.0, monetary=10.0, now=now)
    adapter.settle(
        scope,
        "run:arm-0",
        tokens=None,
        monetary=None,
        usages=(ModelUsage("m-test", 1000, 500),),
        wall_seconds=1.0,
        parallel_work=1,
    )
    adapter.record_model_call(
        scope, "prop-1", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("m-test", 10, 10),), wall_seconds=0.1
    )

    records = adapter.read_records(scope)

    assert records is not None and [(item.execution_id, item.arm) for item in records] == [
        ("run:arm-0", True),
        ("prop-1", False),
    ]
    assert (records[0].actual_tokens, records[0].actual_monetary) == (1500.0, 2.0)
    assert adapter.read_limits(scope) == limits
    envelope = AdasSearchEnvelope(100_000.0, 50.0, limits.deadline_at, 1, 4, None)
    report = build_search_budget_report(
        envelope,
        records=records,
        bound_limits=adapter.read_limits(scope),
        usage=adapter.read_usage(scope),
        now=now,
        candidates_admitted=0,
        peak_parallelism=1,
        dispatched=1,
        stops=(),
        search_run_id="run",
    )
    # The proposal call consumes the envelope too, without counting as an execution.
    assert report.totals is not None and report.totals.consumed_tokens == 1520.0
    assert report.totals.executions == 1
    assert report.charged_monetary == pytest.approx(2.03)
    assert report.consistent
    assert report.envelope.candidates is None


# -------------------------------------------------- the owner accounting keeps the candidate limit


def _owner_adapter(store: Any = None) -> OwnerAggregateAccountingAdapter:
    prices = StaticPriceSource({"m-test": ModelPrice("test-fixture-price", 1.0, 2.0)})
    return OwnerAggregateAccountingAdapter(ExecutionAggregateAccounting(prices, store=store))


def test_owner_accounting_enforces_a_durable_candidate_limit_in_one_step() -> None:
    from intergrax.runtime.execution.budget.aggregate_accounting import InMemoryAccountingEventLog

    store = InMemoryAccountingEventLog()
    scope = AdasExperimentScope("tenant-a", "ws-a", "scope-owner-candidates")
    now = datetime.now(UTC)
    limits = AdasExperimentLimits(5, 100_000.0, 50.0, now + timedelta(hours=1))
    first = _owner_adapter(store)
    first.open_scope(scope, limits)
    # Not bound yet: a candidate reservation is unknown accounting, never unlimited.
    with pytest.raises(AdasAccountingRefused) as unbound:
        first.reserve_candidate(scope, "c0", tokens=1.0, monetary=1.0, now=now)
    assert unbound.value.refusal is AdasBudgetRefusal.ACCOUNTING_UNKNOWN
    assert first.read_candidates(scope) is None
    first.bind_candidate_limit(scope, 2)
    first.reserve_candidate(scope, "c1", tokens=1.0, monetary=1.0, now=now)
    first.reserve_candidate(scope, "c2", tokens=1.0, monetary=1.0, now=now)
    with pytest.raises(AdasAccountingRefused) as refused:
        first.reserve_candidate(scope, "c3", tokens=1.0, monetary=1.0, now=now)
    assert refused.value.refusal is AdasBudgetRefusal.CANDIDATES_EXHAUSTED
    assert first.read_usage(scope).executions == 2  # the refused candidate took no execution slot

    # A restart replays the owner's event log: the limit and the slots taken are still there.
    second = _owner_adapter(store)
    second.open_scope(scope, limits)
    assert second.read_candidates(scope) == 2
    with pytest.raises(AdasAccountingError):
        second.bind_candidate_limit(scope, 3)
    second.bind_candidate_limit(scope, 2)  # the same value is idempotent
    with pytest.raises(AdasAccountingRefused):
        second.reserve_candidate(scope, "c4", tokens=1.0, monetary=1.0, now=now)
    second.reserve(scope, "baseline", tokens=1.0, monetary=1.0, now=now)  # no candidate slot
    assert second.read_candidates(scope) == 2


def test_a_w2_search_on_the_owner_accounting_opens_with_a_candidate_limit(tmp_path: Path) -> None:
    probe = _make(tmp_path, 1, max_candidates=2)
    probe.runner.accounting = _owner_adapter()
    probe.runner.open()  # no admission_rejected_unknown_accounting: the owner keeps the candidate count
    assert probe.runner.accounting.read_candidates(probe.runner.scope) == 0


def test_owner_record_view_leaves_an_unmeasured_reservation_amount_unknown_not_zero() -> None:
    from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasReservationRecord

    record = AdasReservationRecord("r", 10.0, None, False, None, None)
    totals = rederive_totals([record])
    assert totals.reserved_monetary is None  # an open reservation whose amount is unknown is not 0.0


def test_the_cost_bound_declares_the_only_routes_an_arm_may_use() -> None:
    prices = StaticPriceSource({"a": ModelPrice("test-fixture-price", 1.0, 3.0)})
    assert AdasPriceCostBound(prices, (("", "a"),)).priced_routes() == (("", "a"),)
    assert AdasPriceCostBound(prices, (("", "a"), ("", "missing"))).priced_routes() is None  # unpriced: no route


def test_the_runner_hands_the_declared_routes_and_the_highest_price_to_every_arm(tmp_path: Path) -> None:
    probe = _make(tmp_path, 2, cost_bound=fixture_cost_bound(200.0))
    _run(probe, _arms(2))
    seen = {(item.priced_routes, item.max_cost_per_token) for item in probe.port.requests}
    bound = fixture_cost_bound(200.0)
    assert seen == {(bound.priced_routes(), bound.max_cost_per_token())}
    assert None not in {route for route, _ in seen}
