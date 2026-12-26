# © Artur Czarnecki. All rights reserved.

"""AHS-W5-01: a model call is reserved in the owner before dispatch and settled after it."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasExperimentLimits,
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.model_call_accounting import ModelCallGate
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import (
    OwnerAggregateAccountingAdapter,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    AdasAccountingRefused,
)
from intergrax.runtime.execution.budget.aggregate_accounting import (
    AccountingEvent,
    AccountingScope,
    ConsumptionKind,
    ExecutionAggregateAccounting,
    ModelPrice,
    ModelUsage,
    StaticPriceSource,
)
from intergrax.runtime.execution.budget.sqlite_accounting_store import SqliteAccountingEventLog

pytestmark = pytest.mark.unit

_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_DEADLINE = _NOW + timedelta(hours=1)
_SCOPE = AdasExperimentScope("tenant-a", "ws-a", "scope/lab")
_LIMITS = AdasExperimentLimits(10, 1000.0, 50.0, _DEADLINE)
_PRICES = StaticPriceSource({"m-judge": ModelPrice("p1", 1.0, 1.0)})


class _CostBound:
    def priced_routes(self) -> tuple[tuple[str, str], ...]:
        return (("", "m-judge"),)

    def max_cost_per_token(self) -> float:
        return 0.001


class _Judge:
    """A model-backed component: at most 300 tokens a call, 100 used."""

    def __init__(self) -> None:
        self._pending: tuple[ModelUsage, ...] = ()

    def max_call_usage(self) -> ModelUsage:
        return ModelUsage("m-judge", 200, 100)

    def drain_model_usages(self) -> tuple[ModelUsage, ...]:
        drained, self._pending = self._pending, ()
        return drained

    def use(self) -> None:
        self._pending = (ModelUsage("m-judge", 80, 20),)


def _adapter(db: Path) -> OwnerAggregateAccountingAdapter:
    adapter = OwnerAggregateAccountingAdapter(ExecutionAggregateAccounting(_PRICES, store=SqliteAccountingEventLog(db)))
    adapter.open_scope(_SCOPE, _LIMITS)
    return adapter


def _call(adapter: OwnerAggregateAccountingAdapter, during: Callable[[], None]) -> None:
    """One assessment call through the gate; ``during`` runs while it is in flight."""
    judge = _Judge()
    gate = ModelCallGate(
        accounting=adapter,
        scope=_SCOPE,
        search_run_id="run-1",
        token_limit=_LIMITS.token_allowance,
        monetary_limit=_LIMITS.monetary_allowance,
        deadline_at=_DEADLINE,
        cost_bound=_CostBound(),  # type: ignore[arg-type]  # the two methods the gate reads
        clock=lambda: _NOW,
    )

    def dispatch() -> None:
        during()
        judge.use()

    gate.call(judge, ConsumptionKind.ASSESSMENT_CALL, dispatch)


def test_an_arm_reserved_while_a_call_is_in_flight_cannot_pass_the_limit(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path / "accounting.db")
    refusals: list[str] = []

    def reserve_arm() -> None:
        try:
            adapter.reserve(_SCOPE, "arm-1", tokens=800.0, monetary=1.0, now=_NOW)
        except AdasAccountingRefused:
            refusals.append("arm-1")

    _call(adapter, reserve_arm)

    assert refusals == ["arm-1"]
    assert adapter.read_usage(_SCOPE).tokens == 100


def test_a_call_in_flight_is_charged_its_reservation_and_takes_no_execution_slot(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path / "accounting.db")
    seen: list[tuple[int | None, float | None, int]] = []

    def read() -> None:
        usage = adapter.read_usage(_SCOPE)
        seen.append((usage.executions, usage.tokens, len(adapter.read_records(_SCOPE))))

    _call(adapter, read)

    assert seen == [(0, 300.0, 1)]
    assert adapter.read_usage(_SCOPE).tokens == 100
    assert [record.settled for record in adapter.read_records(_SCOPE)] == [True]
    assert adapter.verify(_SCOPE).ok


def test_a_reservation_never_settled_blocks_admission_after_reload(tmp_path: Path) -> None:
    db = tmp_path / "accounting.db"
    adapter = _adapter(db)
    after: list[object] = []

    def reload_as_after_a_crash() -> None:
        # What a process that died here would leave behind, read by the next one.
        reloaded = _adapter(db)
        usage = reloaded.read_usage(_SCOPE)
        after.append((usage.tokens, usage.monetary))
        after.append([record.settled for record in reloaded.read_records(_SCOPE)])
        with pytest.raises(AdasAccountingRefused):
            reloaded.reserve(_SCOPE, "arm-1", tokens=1.0, monetary=0.01, now=_NOW)

    _call(adapter, reload_as_after_a_crash)

    assert after == [(None, None), [False]]


def test_a_log_written_before_model_reservations_replays_unchanged(tmp_path: Path) -> None:
    db = tmp_path / "accounting.db"
    log = SqliteAccountingEventLog(db)
    scope = AccountingScope("tenant-a", "ws-a", "scope/lab")

    def record(kind: ConsumptionKind, tokens: int, execution: str) -> dict[str, object]:
        return {
            "kind": kind.value,
            "usages": [["m-judge", tokens, 0, ""]],
            "wall_seconds": 1.0,
            "parallel_work": 1,
            "tokens": tokens,
            "monetary": tokens / 1000.0,
            "price_refs": ["p1"],
            "execution_id": execution,
        }

    for kind, key, payload in (
        (
            "scope_opened",
            "",
            {
                "max_executions": 10,
                "token_allowance": 1000.0,
                "monetary_allowance": 50.0,
                "deadline_at": _DEADLINE.isoformat(),
            },
        ),
        ("reserved", "arm-1", {"tokens": 500.0, "monetary": 1.0}),
        ("record", "arm-1", record(ConsumptionKind.ARM_EXECUTION, 200, "")),
        ("record", "call-1", record(ConsumptionKind.ASSESSMENT_CALL, 100, "")),
    ):
        log.append(AccountingEvent(scope, kind, key, payload))

    owner = ExecutionAggregateAccounting(_PRICES, store=SqliteAccountingEventLog(db))

    usage = owner.read_usage(scope)
    assert (usage.executions, usage.tokens, usage.monetary) == (1, 300.0, pytest.approx(0.3))
    assert [record.record_id for record in owner.records(scope)] == ["arm-1", "call-1"]
    assert owner.verify(scope).ok
