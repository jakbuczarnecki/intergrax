# © Artur Czarnecki. All rights reserved.

"""AHS-XP-02 acceptance: owner aggregate accounting, price source, ADAS consumption adapter."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasBudgetRefusal,
    AdasExperimentBudgetGuard,
    AdasExperimentLimits,
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import (
    OwnerAggregateAccountingAdapter,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    AdasAccountingRefused,
)
from intergrax.runtime.execution.budget.aggregate_accounting import (
    ConsumptionKind,
    ExecutionAggregateAccounting,
    ModelPrice,
    ModelUsage,
    StaticPriceSource,
    rederive_usage,
)

pytestmark = pytest.mark.unit

_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_SCOPE = AdasExperimentScope("tenant-a", "ws-a", "scope/lab")
_LIMITS = AdasExperimentLimits(10, 100_000.0, 50.0, _NOW + timedelta(hours=1))
_PRICES = StaticPriceSource({"m-arm": ModelPrice("p1", 1.0, 2.0), "m-aux": ModelPrice("p1", 0.5, 1.0)})


def _setup(prices: StaticPriceSource = _PRICES) -> tuple[ExecutionAggregateAccounting, OwnerAggregateAccountingAdapter]:
    owner = ExecutionAggregateAccounting(prices)
    adapter = OwnerAggregateAccountingAdapter(owner)
    adapter.open_scope(_SCOPE, _LIMITS)
    return owner, adapter


def _arm(adapter: OwnerAggregateAccountingAdapter, name: str, usage: ModelUsage) -> None:
    adapter.reserve(_SCOPE, name, tokens=5000.0, monetary=10.0, now=_NOW)
    adapter.settle(_SCOPE, name, tokens=None, monetary=None, usages=(usage,), wall_seconds=2.0, parallel_work=2)


def test_rederived_totals_equal_adas_reported_totals() -> None:
    owner, adapter = _setup()
    _arm(adapter, "base", ModelUsage("m-arm", 1000, 500))
    _arm(adapter, "cand", ModelUsage("m-arm", 2000, 100))
    adapter.record_model_call(
        _SCOPE, "prop-1", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("m-aux", 400, 100),), wall_seconds=0.5
    )
    reported = adapter.read_usage(_SCOPE)  # what the ADAS guard sees
    scope = next(iter(owner._books))
    rederived = rederive_usage(owner.records(scope), _PRICES)
    assert (reported.executions, reported.tokens, reported.monetary) == (
        rederived.executions,
        rederived.tokens,
        rederived.monetary,
    )
    assert reported.tokens == 1500 + 2100 + 500
    # (1.0 + 1.0) + (2.0 + 0.2) + (0.2 + 0.1)
    assert reported.monetary == pytest.approx(4.5)
    assert owner.rederive(scope) == rederived


def test_model_calls_for_proposal_diagnosis_assessment_appear_in_aggregate() -> None:
    owner, adapter = _setup()
    for i, kind in enumerate(
        (ConsumptionKind.PROPOSAL_CALL, ConsumptionKind.DIAGNOSIS_CALL, ConsumptionKind.ASSESSMENT_CALL)
    ):
        adapter.record_model_call(_SCOPE, f"c{i}", kind, (ModelUsage("m-aux", 100, 100),), wall_seconds=1.5)
    scope = next(iter(owner._books))
    agg = owner.aggregate(scope)
    assert agg.usage.tokens == 600
    assert agg.usage.executions == 0
    assert agg.wall_seconds == pytest.approx(4.5)
    assert set(agg.model_calls_by_kind) == {
        ConsumptionKind.PROPOSAL_CALL,
        ConsumptionKind.DIAGNOSIS_CALL,
        ConsumptionKind.ASSESSMENT_CALL,
    }


def test_wall_clock_and_parallel_work_are_aggregated() -> None:
    owner, adapter = _setup()
    _arm(adapter, "a", ModelUsage("m-arm", 10, 10))
    _arm(adapter, "b", ModelUsage("m-arm", 10, 10))
    agg = owner.aggregate(next(iter(owner._books)))
    assert agg.wall_seconds == pytest.approx(4.0)
    assert agg.peak_parallel_work == 2


def test_unreconciled_arm_blocks_further_admission() -> None:
    _, adapter = _setup()
    adapter.reserve(_SCOPE, "arm-1", tokens=100.0, monetary=1.0, now=_NOW)
    adapter.settle(_SCOPE, "arm-1", tokens=None, monetary=None, wall_seconds=1.0, parallel_work=1)  # no usages: unknown
    with pytest.raises(AdasAccountingRefused) as caught:
        adapter.reserve(_SCOPE, "arm-2", tokens=1.0, monetary=0.0, now=_NOW)
    assert caught.value.refusal is AdasBudgetRefusal.ACCOUNTING_UNKNOWN
    guard = AdasExperimentBudgetGuard(_SCOPE, _LIMITS, adapter)
    assert guard.check(requested=_SCOPE, now=_NOW).refusal is AdasBudgetRefusal.ACCOUNTING_UNKNOWN


def test_unpriced_model_leaves_arm_unknown_and_blocks() -> None:
    _, adapter = _setup()
    adapter.reserve(_SCOPE, "arm-1", tokens=100.0, monetary=1.0, now=_NOW)
    adapter.settle(
        _SCOPE,
        "arm-1",
        tokens=None,
        monetary=None,
        usages=(ModelUsage("unpriced", 5, 5),),
        wall_seconds=1.0,
        parallel_work=1,
    )
    guard = AdasExperimentBudgetGuard(_SCOPE, _LIMITS, adapter)
    assert guard.check(requested=_SCOPE, now=_NOW).refusal is AdasBudgetRefusal.ACCOUNTING_UNKNOWN


def test_reservation_is_charged_until_reconciled_and_limits_hold() -> None:
    _, adapter = _setup()
    adapter.reserve(_SCOPE, "a", tokens=90_000.0, monetary=1.0, now=_NOW)
    with pytest.raises(AdasAccountingRefused) as caught:
        adapter.reserve(_SCOPE, "b", tokens=20_000.0, monetary=1.0, now=_NOW)
    assert caught.value.refusal is AdasBudgetRefusal.TOKENS_EXHAUSTED


def test_guard_reads_owner_usage_and_unopened_scope_is_unknown() -> None:
    owner = ExecutionAggregateAccounting(_PRICES)
    adapter = OwnerAggregateAccountingAdapter(owner)
    guard = AdasExperimentBudgetGuard(_SCOPE, _LIMITS, adapter)
    assert guard.check(requested=_SCOPE, now=_NOW).refusal is AdasBudgetRefusal.ACCOUNTING_UNKNOWN
    adapter.open_scope(_SCOPE, _LIMITS)
    assert guard.check(requested=_SCOPE, now=_NOW).admitted


def test_scopes_are_isolated() -> None:
    _, adapter = _setup()
    other = AdasExperimentScope("tenant-b", "ws-a", "scope/lab")
    _arm(adapter, "a", ModelUsage("m-arm", 10, 10))
    assert adapter.read_usage(other).tokens is None


# --- production path: the controller's default accounting is the owner port ---

from intergrax.runtime.adaptive.agent_design_search.search_controller import _ArmMeter  # noqa: E402
from intergrax.runtime.execution.budget.aggregate_accounting import (  # noqa: E402
    AccountingLimits,  # noqa: E402
    AccountingRefusal,
    AccountingScope,
    AggregateAccountingRefused,
)
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import _lab_search  # noqa: E402
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller_gaps import (  # noqa: E402
    _RecordingPort,
)


@pytest.mark.asyncio
async def test_test_seam_arms_settle_from_reports_and_are_not_re_derivable() -> None:
    """The explicit bridge is a test seam: its totals are reports, so the owner cannot verify them."""
    port = _RecordingPort()
    controller, objective, _, _ = _lab_search(port)
    assert controller._accounting is None  # nothing injected: the owner port is the default
    result = await controller.run(objective)
    assert result.status == "completed"
    owner = controller._owner_default._owner
    scope = AccountingScope(
        objective.envelope.tenant_id, objective.envelope.workspace_id, objective.envelope.accepted_scope_ref
    )
    records = owner.records(scope)
    assert len(records) == 2 == len(port.requests)
    assert owner.read_usage(scope).executions == 2
    # Reported totals are not canonical records: they must not verify (the production path uses
    # the canonical execution records, see test_ahs_xp_02_production_accounting).
    assert owner.rederive(scope).tokens is None
    assert not owner.verify(scope).ok


class _RefusingOwner(ExecutionAggregateAccounting):
    def reserve(self, scope, execution_id, *, tokens, monetary, now):  # type: ignore[no-untyped-def]
        raise AggregateAccountingRefused(AccountingRefusal.EXECUTIONS_EXHAUSTED)


@pytest.mark.asyncio
async def test_production_path_fails_closed_when_owner_refuses() -> None:
    port = _RecordingPort()
    controller, objective, _, _ = _lab_search(port)
    controller._owner_default = OwnerAggregateAccountingAdapter(_RefusingOwner(_PRICES))
    result = await controller.run(objective)
    assert result.status == "failed"
    assert "executions_exhausted" in str(result.model_dump(mode="json"))
    assert port.requests == []  # nothing was dispatched without owner admission


@pytest.mark.asyncio
async def test_owner_settlement_failure_does_not_support_a_success() -> None:
    class _SettleFails(ExecutionAggregateAccounting):
        def reconcile_reported(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            raise RuntimeError("owner down")

    port = _RecordingPort()
    controller, objective, _, _ = _lab_search(port)
    controller._owner_default = OwnerAggregateAccountingAdapter(_SettleFails(_PRICES))
    result = await controller.run(objective)
    assert result.status == "failed"


# --- measurements: unknown is None, never zero ---


def test_aggregate_dimensions_are_none_for_a_scope_that_was_never_opened() -> None:
    owner = ExecutionAggregateAccounting(_PRICES)
    scope = AccountingScope(_SCOPE.tenant_id, _SCOPE.workspace_id, _SCOPE.accepted_scope_ref)
    aggregate = owner.aggregate(scope)
    assert aggregate.wall_seconds is None and aggregate.peak_parallel_work is None


def test_aggregate_dimensions_of_an_opened_empty_scope_are_measured_zero() -> None:
    owner, _ = _setup()
    aggregate = owner.aggregate(next(iter(owner._books)))
    assert (aggregate.wall_seconds, aggregate.peak_parallel_work) == (0.0, 0)


def test_unmeasured_model_call_makes_the_wall_total_none_not_a_partial_sum() -> None:
    owner, adapter = _setup()
    _arm(adapter, "base", ModelUsage("m-arm", 1000, 500))
    adapter.record_model_call(
        _SCOPE, "p1", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("m-aux", 10, 10),), wall_seconds=None
    )
    scope = next(iter(owner._books))
    record = next(r for r in owner.records(scope) if r.record_id == "p1")
    assert record.wall_seconds is None
    aggregate = owner.aggregate(scope)
    assert aggregate.wall_seconds is None  # the measured arm's 2.0 is not reported as the total
    assert aggregate.peak_parallel_work == 2  # parallel work was measured everywhere


def test_unknown_arm_makes_both_dimensions_none() -> None:
    owner, adapter = _setup()
    _arm(adapter, "base", ModelUsage("m-arm", 1000, 500))
    adapter.reserve(_SCOPE, "bad", tokens=10.0, monetary=1.0, now=_NOW)
    adapter.settle(_SCOPE, "bad", tokens=1.0, monetary=1.0, wall_seconds=None, parallel_work=None)
    aggregate = owner.aggregate(next(iter(owner._books)))
    assert aggregate.wall_seconds is None and aggregate.peak_parallel_work is None
    assert aggregate.usage.tokens is None


def test_unreconciled_arm_makes_both_dimensions_none() -> None:
    owner, adapter = _setup()
    _arm(adapter, "base", ModelUsage("m-arm", 1000, 500))
    adapter.reserve(_SCOPE, "inflight", tokens=10.0, monetary=1.0, now=_NOW)
    aggregate = owner.aggregate(next(iter(owner._books)))
    assert aggregate.wall_seconds is None and aggregate.peak_parallel_work is None


@pytest.mark.parametrize(("wall", "parallel"), [(None, 1), (1.0, None), (None, None)])
@pytest.mark.parametrize("canonical", [True, False])
def test_missing_arm_measurement_is_unknown_on_every_settle_path(
    wall: float | None, parallel: int | None, canonical: bool
) -> None:
    owner, adapter = _setup()
    adapter.reserve(_SCOPE, "a", tokens=10.0, monetary=1.0, now=_NOW)
    if canonical:
        usages = (ModelUsage("m-arm", 1, 1),)
        adapter.settle(
            _SCOPE, "a", tokens=None, monetary=None, usages=usages, wall_seconds=wall, parallel_work=parallel
        )
    else:
        adapter.settle(_SCOPE, "a", tokens=1.0, monetary=1.0, wall_seconds=wall, parallel_work=parallel)
    assert owner.records(next(iter(owner._books))) == ()  # never recorded with a zero default
    assert adapter.read_usage(_SCOPE).tokens is None
    with pytest.raises(AdasAccountingRefused):  # fail closed: the unknown arm blocks further admission
        adapter.reserve(_SCOPE, "b", tokens=10.0, monetary=1.0, now=_NOW)


def test_invalid_model_call_wall_time_is_an_error() -> None:
    _, adapter = _setup()
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(Exception, match="model call"):
            adapter.record_model_call(
                _SCOPE, "x", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("m-aux", 1, 1),), wall_seconds=bad
            )


def test_unmeasured_model_call_survives_a_durable_replay(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from intergrax.runtime.execution.budget.sqlite_accounting_store import SqliteAccountingEventLog

    db = tmp_path / "a.db"
    first = ExecutionAggregateAccounting(_PRICES, store=SqliteAccountingEventLog(db))
    first.open_scope(AccountingScope("t", "w", "s"), AccountingLimits(5, 1000.0, 10.0, _NOW + timedelta(hours=1)))
    first.record_model_call(
        AccountingScope("t", "w", "s"),
        "c",
        ConsumptionKind.PROPOSAL_CALL,
        (ModelUsage("m-aux", 1, 1),),
        wall_seconds=None,
    )
    first._store.close()  # type: ignore[attr-defined]
    second = ExecutionAggregateAccounting(_PRICES, store=SqliteAccountingEventLog(db))
    assert second.records(AccountingScope("t", "w", "s"))[0].wall_seconds is None
    second._store.close()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_seam_path_carries_the_measurement_and_a_missing_one_is_unknown() -> None:
    port = _RecordingPort()
    controller, objective, _, _ = _lab_search(port)
    ticks = iter(float(n) * 0.25 for n in range(100))
    controller._arm_meter = _ArmMeter(clock=lambda: next(ticks))
    result = await controller.run(objective)
    assert result.status == "completed"
    owner = controller._owner_default._owner
    scope = AccountingScope(
        objective.envelope.tenant_id, objective.envelope.workspace_id, objective.envelope.accepted_scope_ref
    )
    records = owner.records(scope)
    assert len(records) == 2
    assert all(r.wall_seconds is not None and r.wall_seconds > 0.0 for r in records)  # not the 0.0 default
    assert all(r.parallel_work == 1 for r in records)
    assert owner.aggregate(scope).wall_seconds == pytest.approx(sum(r.wall_seconds for r in records))


@pytest.mark.asyncio
async def test_seam_path_without_a_clock_leaves_the_arms_unknown() -> None:
    def broken() -> float:
        raise OSError("no clock")

    port = _RecordingPort()
    controller, objective, _, _ = _lab_search(port)
    controller._arm_meter = _ArmMeter(clock=broken)
    await controller.run(objective)
    owner = controller._owner_default._owner
    scope = AccountingScope(
        objective.envelope.tenant_id, objective.envelope.workspace_id, objective.envelope.accepted_scope_ref
    )
    assert owner.records(scope) == ()  # never recorded with 0.0 seconds
    assert owner.read_usage(scope).tokens is None
    assert owner.aggregate(scope).wall_seconds is None


def test_settle_without_a_measurement_leaves_the_arm_unknown_not_zero_and_one() -> None:
    owner, adapter = _setup()
    adapter.reserve(_SCOPE, "a", tokens=10.0, monetary=1.0, now=_NOW)
    adapter.settle(_SCOPE, "a", tokens=1.0, monetary=1.0)  # the port form: no measurement given
    assert owner.records(next(iter(owner._books))) == ()
    assert adapter.read_usage(_SCOPE).tokens is None
