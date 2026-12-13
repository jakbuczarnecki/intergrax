# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P22: usage is validated before anything is appended; one id namespace for reserve and calls."""

from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.runtime.execution.budget.aggregate_accounting import (
    AccountingLimits,
    AccountingScope,
    AggregateAccountingError,
    ConsumptionKind,
    ExecutionAggregateAccounting,
    InMemoryAccountingEventLog,
    ModelPrice,
    ModelUsage,
    StaticPriceSource,
)
from intergrax.runtime.execution.budget.sqlite_accounting_store import SqliteAccountingEventLog

pytestmark = pytest.mark.unit

_SCOPE = AccountingScope("tenant-a", "ws-a", "scope/p22")
_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_LIMITS = AccountingLimits(5, 100_000.0, 50.0, _NOW + timedelta(hours=1))
_PRICES = StaticPriceSource({"m": ModelPrice("p-v1", 1.0, 2.0)})
_BAD = [-1, math.nan, math.inf, -math.inf, True, "5", 2.5, None]


def _bypass(input_tokens: object, output_tokens: object = 1) -> ModelUsage:
    """A usage that skipped construction-time validation (the port must still refuse it)."""
    usage = ModelUsage("m", 1, 1)
    object.__setattr__(usage, "input_tokens", input_tokens)
    object.__setattr__(usage, "output_tokens", output_tokens)
    return usage


@pytest.fixture(params=["memory", "sqlite"])
def owner(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[ExecutionAggregateAccounting]:
    store = InMemoryAccountingEventLog() if request.param == "memory" else SqliteAccountingEventLog(tmp_path / "a.db")
    accounting = ExecutionAggregateAccounting(_PRICES, store=store)
    accounting.open_scope(_SCOPE, _LIMITS)
    yield accounting
    close = getattr(store, "close", None)
    if close is not None:
        close()


@pytest.mark.parametrize("bad", _BAD, ids=repr)
def test_constructor_refuses_invalid_token_counts(bad: object) -> None:
    with pytest.raises(AggregateAccountingError):
        ModelUsage("m", bad, 1)  # type: ignore[arg-type]
    with pytest.raises(AggregateAccountingError):
        ModelUsage("m", 1, bad)  # type: ignore[arg-type]


def test_integral_float_is_accepted_and_normalised_to_int() -> None:
    usage = ModelUsage("m", 3.0, 4.0)  # type: ignore[arg-type]
    assert (usage.input_tokens, usage.output_tokens) == (3, 4)
    assert type(usage.input_tokens) is int and usage.tokens == 7


@pytest.mark.parametrize("bad", _BAD, ids=repr)
def test_record_model_call_refuses_invalid_usage_and_leaves_state(
    owner: ExecutionAggregateAccounting, bad: object
) -> None:
    owner.record_model_call(_SCOPE, "ok", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("m", 10, 10),), wall_seconds=0.1)
    store = owner._store
    events, usage = store.load(), owner.read_usage(_SCOPE)
    with pytest.raises(AggregateAccountingError):
        owner.record_model_call(_SCOPE, "bad", ConsumptionKind.PROPOSAL_CALL, (_bypass(bad),), wall_seconds=0.1)
    assert store.load() == events
    assert owner.read_usage(_SCOPE) == usage
    assert [r.record_id for r in owner.records(_SCOPE)] == ["ok"]
    # the id was not consumed: a valid retry succeeds and a fresh owner over the same store replays cleanly
    owner.record_model_call(_SCOPE, "bad", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("m", 1, 1),), wall_seconds=0.1)
    replayed = ExecutionAggregateAccounting(_PRICES, store=store)
    assert replayed.read_usage(_SCOPE) == owner.read_usage(_SCOPE)


@pytest.mark.parametrize("bad", _BAD, ids=repr)
def test_reconcile_refuses_invalid_usage_and_leaves_state(owner: ExecutionAggregateAccounting, bad: object) -> None:
    owner.reserve(_SCOPE, "arm-1", tokens=100.0, monetary=1.0, now=_NOW)
    events, usage = owner._store.load(), owner.read_usage(_SCOPE)
    with pytest.raises(AggregateAccountingError):
        owner.reconcile(_SCOPE, "arm-1", (_bypass(bad),), wall_seconds=0.1, parallel_work=1)
    assert owner._store.load() == events
    assert owner.read_usage(_SCOPE) == usage


def test_reserve_refuses_id_used_by_model_call(owner: ExecutionAggregateAccounting) -> None:
    owner.record_model_call(_SCOPE, "c1", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("m", 10, 10),), wall_seconds=0.1)
    events, usage = owner._store.load(), owner.read_usage(_SCOPE)
    with pytest.raises(AggregateAccountingError, match="already accounted"):
        owner.reserve(_SCOPE, "c1", tokens=1.0, monetary=0.0, now=_NOW)
    assert owner._store.load() == events
    assert owner.read_usage(_SCOPE) == usage


def test_model_call_refuses_id_used_by_reservation(owner: ExecutionAggregateAccounting) -> None:
    owner.reserve(_SCOPE, "a1", tokens=1.0, monetary=0.0, now=_NOW)
    with pytest.raises(AggregateAccountingError, match="already accounted"):
        owner.record_model_call(_SCOPE, "a1", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("m", 1, 1),), wall_seconds=0.1)


def test_replay_of_stored_records_is_unchanged(tmp_path: Path) -> None:
    store = SqliteAccountingEventLog(tmp_path / "r.db")
    first = ExecutionAggregateAccounting(_PRICES, store=store)
    first.open_scope(_SCOPE, _LIMITS)
    first.reserve(_SCOPE, "a1", tokens=5.0, monetary=0.5, now=_NOW)
    first.record_model_call(_SCOPE, "c1", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("m", 3.0, 4),), wall_seconds=0.1)  # type: ignore[arg-type]
    second = ExecutionAggregateAccounting(_PRICES, store=store)
    assert second.read_usage(_SCOPE) == first.read_usage(_SCOPE)
    assert second.records(_SCOPE) == first.records(_SCOPE)
    store.close()
