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
    AdasExperimentLimits,
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.search_envelope import (
    AdasSearchEnvelope,
    rederive_totals,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    SQLiteAdasAggregateAccounting,
)
from intergrax.runtime.adaptive.agent_design_search.trials import AdasTrialStopped, W2TrialRunner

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
            deadline_at=datetime.now(UTC) + timedelta(hours=1),
        ),
        width=width,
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
    assert report.candidates_admitted <= report.envelope.candidates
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
