# © Artur Czarnecki. All rights reserved.

"""AHE-W5-01 durable aggregate accounting: restart, single charge, isolation, fail closed."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasAggregateUsage,
    AdasBudgetRefusal,
    AdasExperimentBudgetGuard,
    AdasExperimentLimits,
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    AdasAccountingError,
    AdasAccountingRefused,
    SQLiteAdasAggregateAccounting,
)

pytestmark = pytest.mark.unit

_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_SCOPE = AdasExperimentScope("tenant-a", "ws-a", "scope/lab")
_LIMITS = AdasExperimentLimits(
    max_executions=4,
    token_allowance=1_000.0,
    monetary_allowance=5.0,
    deadline_at=_NOW + timedelta(minutes=10),
)


def _opened(path: Path, limits: AdasExperimentLimits = _LIMITS) -> SQLiteAdasAggregateAccounting:
    accounting = SQLiteAdasAggregateAccounting(path)
    accounting.open_scope(_SCOPE, limits)
    return accounting


def _reserve(
    accounting: SQLiteAdasAggregateAccounting,
    execution_id: str,
    *,
    scope: AdasExperimentScope = _SCOPE,
    tokens: float = 100.0,
    monetary: float = 1.0,
    now: datetime = _NOW,
) -> None:
    accounting.reserve(scope, execution_id, tokens=tokens, monetary=monetary, now=now)


def _refusal(action: Callable[[], None]) -> AdasBudgetRefusal:
    with pytest.raises(AdasAccountingRefused) as caught:
        action()
    return caught.value.refusal


def test_open_reservation_stays_charged_after_restart(tmp_path: Path) -> None:
    path = tmp_path / "budget.sqlite"
    with _opened(path) as accounting:
        _reserve(accounting, "exec-1")
    with _opened(path) as accounting:
        assert accounting.read_usage(_SCOPE) == AdasAggregateUsage(1, 100.0, 1.0)
        with pytest.raises(AdasAccountingError, match="already accounted"):
            _reserve(accounting, "exec-1")
        accounting.settle(_SCOPE, "exec-1", tokens=40.0, monetary=0.25)
    with _opened(path) as accounting:
        assert accounting.read_usage(_SCOPE) == AdasAggregateUsage(1, 40.0, 0.25)
        accounting.settle(_SCOPE, "exec-1", tokens=40.0, monetary=0.25)
        with pytest.raises(AdasAccountingError, match="conflicting"):
            accounting.settle(_SCOPE, "exec-1", tokens=1.0, monetary=0.25)
        with pytest.raises(AdasAccountingError, match="conflicting"):
            accounting.settle(_SCOPE, "exec-1", tokens=None, monetary=0.25)
        assert accounting.read_usage(_SCOPE) == AdasAggregateUsage(1, 40.0, 0.25)


@pytest.mark.parametrize(
    ("changes", "refusal"),
    [
        ({"max_executions": 1}, AdasBudgetRefusal.EXECUTIONS_EXHAUSTED),
        ({"token_allowance": 199.0}, AdasBudgetRefusal.TOKENS_EXHAUSTED),
        ({"monetary_allowance": 1.5}, AdasBudgetRefusal.COST_EXHAUSTED),
    ],
)
def test_reservation_beyond_a_limit_writes_nothing(
    tmp_path: Path, changes: dict[str, object], refusal: AdasBudgetRefusal
) -> None:
    with _opened(tmp_path / "budget.sqlite", replace(_LIMITS, **changes)) as accounting:
        _reserve(accounting, "exec-1")
        assert _refusal(lambda: _reserve(accounting, "exec-2")) is refusal
        assert accounting.read_usage(_SCOPE) == AdasAggregateUsage(1, 100.0, 1.0)


@pytest.mark.parametrize(
    ("changes", "refusal"),
    [
        ({"token_allowance": 100.0}, AdasBudgetRefusal.TOKENS_EXHAUSTED),
        ({"monetary_allowance": 1.0}, AdasBudgetRefusal.COST_EXHAUSTED),
    ],
)
def test_spent_allowance_refuses_a_zero_reservation(
    tmp_path: Path, changes: dict[str, object], refusal: AdasBudgetRefusal
) -> None:
    with _opened(tmp_path / "budget.sqlite", replace(_LIMITS, **changes)) as accounting:
        _reserve(accounting, "exec-1")
        assert _refusal(lambda: _reserve(accounting, "exec-2", tokens=0.0, monetary=0.0)) is refusal


def test_deadline_unknown_scope_and_unknown_amounts_refuse(tmp_path: Path) -> None:
    with _opened(tmp_path / "budget.sqlite") as accounting:
        late = _LIMITS.deadline_at
        assert _refusal(lambda: _reserve(accounting, "e", now=late)) is AdasBudgetRefusal.DEADLINE_EXCEEDED
        for amount in (float("nan"), float("inf"), -1.0):
            assert _refusal(lambda: _reserve(accounting, "e", tokens=amount)) is AdasBudgetRefusal.ACCOUNTING_UNKNOWN
        other = replace(_SCOPE, accepted_scope_ref="scope/never-opened")
        assert _refusal(lambda: _reserve(accounting, "e", scope=other)) is AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE
        assert accounting.read_usage(other) == AdasAggregateUsage(None, None, None)
        assert accounting.read_usage(_SCOPE) == AdasAggregateUsage(0, 0.0, 0.0)


def test_limits_cannot_be_rebound(tmp_path: Path) -> None:
    path = tmp_path / "budget.sqlite"
    _opened(path).close()
    with _opened(path) as accounting:
        with pytest.raises(AdasAccountingError, match="different limits"):
            accounting.open_scope(_SCOPE, replace(_LIMITS, token_allowance=2_000.0))


def test_unknown_settlement_blocks_until_reconciled(tmp_path: Path) -> None:
    with _opened(tmp_path / "budget.sqlite") as accounting:
        _reserve(accounting, "exec-1")
        accounting.settle(_SCOPE, "exec-1", tokens=50.0, monetary=None)
        assert accounting.read_usage(_SCOPE) == AdasAggregateUsage(1, 50.0, None)
        guard = AdasExperimentBudgetGuard(_SCOPE, _LIMITS, accounting)
        assert guard.check(requested=_SCOPE, now=_NOW).refusal is AdasBudgetRefusal.ACCOUNTING_UNKNOWN
        assert _refusal(lambda: _reserve(accounting, "exec-2")) is AdasBudgetRefusal.ACCOUNTING_UNKNOWN
        accounting.settle(_SCOPE, "exec-1", tokens=50.0, monetary=0.5)
        assert guard.check(requested=_SCOPE, now=_NOW).admitted


def test_overshoot_is_recorded_and_refuses_the_next_admission(tmp_path: Path) -> None:
    with _opened(tmp_path / "budget.sqlite") as accounting:
        _reserve(accounting, "exec-1")
        accounting.settle(_SCOPE, "exec-1", tokens=100.0, monetary=9.0)
        guard = AdasExperimentBudgetGuard(_SCOPE, _LIMITS, accounting)
        assert guard.check(requested=_SCOPE, now=_NOW).refusal is AdasBudgetRefusal.COST_EXHAUSTED


def test_scopes_of_other_tenants_are_isolated(tmp_path: Path) -> None:
    with _opened(tmp_path / "budget.sqlite") as accounting:
        _reserve(accounting, "exec-1")
        for foreign in (replace(_SCOPE, tenant_id="tenant-b"), replace(_SCOPE, workspace_id="ws-b")):
            accounting.open_scope(foreign, _LIMITS)
            assert accounting.read_usage(foreign) == AdasAggregateUsage(0, 0.0, 0.0)
            with pytest.raises(AdasAccountingError, match="not reserved"):
                accounting.settle(foreign, "exec-1", tokens=0.0, monetary=0.0)
        assert accounting.read_usage(_SCOPE) == AdasAggregateUsage(1, 100.0, 1.0)


def test_concurrent_connections_never_exceed_the_execution_limit(tmp_path: Path) -> None:
    path = tmp_path / "budget.sqlite"
    _opened(path).close()

    def attempt(index: int) -> bool:
        with SQLiteAdasAggregateAccounting(path) as accounting:
            try:
                _reserve(accounting, f"exec-{index}")
            except AdasAccountingRefused:
                return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        admitted = list(pool.map(attempt, range(8)))
    assert admitted.count(True) == _LIMITS.max_executions


def test_unreadable_database_makes_the_guard_refuse(tmp_path: Path) -> None:
    path = tmp_path / "budget.sqlite"
    path.write_bytes(b"not a database" * 100)
    with SQLiteAdasAggregateAccounting(path) as accounting:
        guard = AdasExperimentBudgetGuard(_SCOPE, _LIMITS, accounting)
        assert guard.check(requested=_SCOPE, now=_NOW).refusal is AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE
