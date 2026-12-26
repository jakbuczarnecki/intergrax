# © Artur Czarnecki. All rights reserved.

"""IIS-W8-02: aggregate budget admission by several owners over one durable store."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier

import pytest
from intergrax.runtime.execution.budget import aggregate_accounting
from intergrax.runtime.execution.budget.aggregate_accounting import (
    AccountingEvent,
    AccountingLimits,
    AccountingRefusal,
    AccountingScope,
    AggregateAccountingError,
    AggregateAccountingRefused,
    ConsumptionKind,
    ExecutionAggregateAccounting,
    InMemoryAccountingEventLog,
    ModelPrice,
    ModelUsage,
    StaticPriceSource,
)
from intergrax.runtime.execution.budget.sqlite_accounting_store import SqliteAccountingEventLog

pytestmark = pytest.mark.unit

_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_SCOPE = AccountingScope("tenant-a", "ws-a", "scope/lab")
_LIMITS = AccountingLimits(100, 1_000.0, 50.0, _NOW + timedelta(hours=1))
_PRICES = StaticPriceSource({"m": ModelPrice("p1", 1.0, 1.0)})


def _owner(store: object) -> ExecutionAggregateAccounting:
    return ExecutionAggregateAccounting(_PRICES, store=store)  # type: ignore[arg-type]


@contextmanager
def _stores(path: Path, count: int = 2) -> Iterator[list[SqliteAccountingEventLog]]:
    stores = [SqliteAccountingEventLog(path) for _ in range(count)]
    try:
        yield stores
    finally:
        for store in stores:
            store.close()


def _reserve(owner: ExecutionAggregateAccounting, key: str, tokens: float = 600.0) -> None:
    owner.reserve(_SCOPE, key, tokens=tokens, monetary=1.0, now=_NOW)


def _reconcile(owner: ExecutionAggregateAccounting, key: str) -> None:
    owner.reconcile_reported(_SCOPE, key, 100.0, 0.5, wall_seconds=1.0, parallel_work=1)


def _call(owner: ExecutionAggregateAccounting, call_id: str) -> None:
    owner.record_model_call(_SCOPE, call_id, ConsumptionKind.PROPOSAL_CALL, (ModelUsage("m", 1, 0),), wall_seconds=1.0)


class _RacingSqliteLog(SqliteAccountingEventLog):
    """A real store where another writer gets in just before the next conditional appends."""

    def __init__(self, path: Path, competitor: ExecutionAggregateAccounting, races: int) -> None:
        super().__init__(path)
        self.competitor = competitor
        self.races = races
        self.attempts = 0

    def append_if_unchanged(self, event: AccountingEvent, expected_scope_events: int) -> bool:
        self.attempts += 1
        if self.races:
            self.races -= 1
            _call(self.competitor, f"competing-{self.attempts}")
        return super().append_if_unchanged(event, expected_scope_events)


class _UnconditionalLog:
    """A durable store that offers only ``append`` and ``load``."""

    is_durable = True

    def __init__(self, inner: SqliteAccountingEventLog) -> None:
        self._inner = inner

    def append(self, event: AccountingEvent) -> None:
        self._inner.append(event)

    def load(self) -> tuple[AccountingEvent, ...]:
        return self._inner.load()


def test_second_owner_cannot_take_units_already_reserved(tmp_path: Path) -> None:
    with _stores(tmp_path / "a.sqlite") as (first_store, second_store):
        first, second = _owner(first_store), _owner(second_store)
        first.open_scope(_SCOPE, _LIMITS)
        second.open_scope(_SCOPE, _LIMITS)
        _reserve(first, "a")
        with pytest.raises(AggregateAccountingRefused) as refused:
            _reserve(second, "b")
        assert refused.value.refusal is AccountingRefusal.TOKENS_EXHAUSTED
        _reserve(second, "c", tokens=400.0)
        assert first.read_usage(_SCOPE) == second.read_usage(_SCOPE)
        assert first.read_usage(_SCOPE).tokens == 1_000.0


def test_concurrent_owners_admit_exactly_the_limit(tmp_path: Path) -> None:
    with _stores(tmp_path / "a.sqlite", 8) as stores:
        owners = [_owner(store) for store in stores]
        owners[0].open_scope(_SCOPE, _LIMITS)
        start = Barrier(len(owners))

        def attempt(index: int) -> bool:
            start.wait()
            try:
                _reserve(owners[index], f"exec-{index}", tokens=250.0)
            except AggregateAccountingRefused as exc:
                assert exc.refusal is AccountingRefusal.TOKENS_EXHAUSTED
                return False
            return True

        with ThreadPoolExecutor(len(owners)) as pool:
            admitted = list(pool.map(attempt, range(len(owners))))
        assert sum(admitted) == 4
        assert owners[0].read_usage(_SCOPE).tokens == 1_000.0


def test_last_candidate_slot_is_taken_once(tmp_path: Path) -> None:
    with _stores(tmp_path / "a.sqlite") as (first_store, second_store):
        first, second = _owner(first_store), _owner(second_store)
        first.open_scope(_SCOPE, _LIMITS)
        first.bind_candidate_limit(_SCOPE, 1)
        second.bind_candidate_limit(_SCOPE, 1)
        with pytest.raises(AggregateAccountingError):
            second.bind_candidate_limit(_SCOPE, 2)
        first.reserve_candidate(_SCOPE, "a", tokens=1.0, monetary=1.0, now=_NOW)
        with pytest.raises(AggregateAccountingRefused) as refused:
            second.reserve_candidate(_SCOPE, "b", tokens=1.0, monetary=1.0, now=_NOW)
        assert refused.value.refusal is AccountingRefusal.CANDIDATES_EXHAUSTED


def test_conflicting_append_is_decided_again(tmp_path: Path) -> None:
    path = tmp_path / "a.sqlite"
    with _stores(path, 1) as (other_store,):
        other = _owner(other_store)
        other.open_scope(_SCOPE, _LIMITS)
        with _RacingSqliteLog(path, other, races=2) as racing:
            _reserve(_owner(racing), "a")
            assert racing.attempts == 3
        usage = other.read_usage(_SCOPE)
        assert (usage.executions, usage.tokens) == (1, 602.0)


def test_conflict_retry_is_bounded_and_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "a.sqlite"
    with _stores(path, 1) as (other_store,):
        other = _owner(other_store)
        other.open_scope(_SCOPE, _LIMITS)
        with _RacingSqliteLog(path, other, races=1_000) as racing:
            with pytest.raises(AggregateAccountingRefused) as refused:
                _reserve(_owner(racing), "a")
            assert refused.value.refusal is AccountingRefusal.UNAVAILABLE
            assert racing.attempts == aggregate_accounting._MAX_APPEND_ATTEMPTS
        assert other.read_usage(_SCOPE).executions == 0


def test_reservation_of_a_lost_process_stays_charged_and_is_reconcilable(tmp_path: Path) -> None:
    path = tmp_path / "a.sqlite"
    with _stores(path, 1) as (survivor_store,):
        survivor = _owner(survivor_store)
        survivor.open_scope(_SCOPE, _LIMITS)
        with _stores(path, 1) as (lost_store,):
            _reserve(_owner(lost_store), "a")
        with pytest.raises(AggregateAccountingRefused):
            _reserve(survivor, "b")
        _reconcile(survivor, "a")
        _reserve(survivor, "b")
        assert survivor.read_usage(_SCOPE).tokens == 700.0


def test_duplicate_delivery_is_charged_once_across_owners(tmp_path: Path) -> None:
    with _stores(tmp_path / "a.sqlite") as (first_store, second_store):
        first, second = _owner(first_store), _owner(second_store)
        first.open_scope(_SCOPE, _LIMITS)
        _reserve(first, "a")
        _call(first, "call-1")
        with pytest.raises(AggregateAccountingError):
            _reserve(second, "a")
        with pytest.raises(AggregateAccountingError):
            _call(second, "call-1")
        _reconcile(second, "a")
        with pytest.raises(AggregateAccountingError):
            _reconcile(first, "a")
        usage = first.read_usage(_SCOPE)
        assert (usage.executions, usage.tokens) == (1, 101.0)
        assert len(second.records(_SCOPE)) == 2


def test_repeated_opening_in_a_stored_log_keeps_reservations(tmp_path: Path) -> None:
    with _stores(tmp_path / "a.sqlite") as (store, reopened):
        owner = _owner(store)
        owner.open_scope(_SCOPE, _LIMITS)
        _reserve(owner, "a")
        store.append(store.load()[0])
        assert _owner(reopened).read_usage(_SCOPE).tokens == 600.0


def test_store_without_conditional_append_admits_nothing(tmp_path: Path) -> None:
    with _stores(tmp_path / "a.sqlite") as (store, writer):
        unconditional = _owner(_UnconditionalLog(store))
        with pytest.raises(AggregateAccountingRefused) as refused:
            unconditional.open_scope(_SCOPE, _LIMITS)
        assert refused.value.refusal is AccountingRefusal.UNAVAILABLE
        _owner(writer).open_scope(_SCOPE, _LIMITS)
        with pytest.raises(AggregateAccountingRefused) as refused:
            _reserve(unconditional, "a")
        assert refused.value.refusal is AccountingRefusal.UNAVAILABLE
        assert len(store.load()) == 1


def test_in_memory_log_shared_by_two_owners_keeps_one_limit() -> None:
    log = InMemoryAccountingEventLog()
    first, second = _owner(log), _owner(log)
    first.open_scope(_SCOPE, _LIMITS)
    _reserve(first, "a")
    with pytest.raises(AggregateAccountingRefused):
        _reserve(second, "b")
