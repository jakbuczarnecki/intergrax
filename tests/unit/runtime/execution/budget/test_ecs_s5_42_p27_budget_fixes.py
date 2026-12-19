# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P27 - release order, replay corruption, snapshot totals, per-call step usage."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

import pytest
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    reset_active_execution_identity,
)
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.budget.aggregate_accounting import (
    AccountingEvent,
    AccountingLimits,
    AccountingScope,
    AggregateAccountingError,
    ConsumptionKind,
    ExecutionAggregateAccounting,
    InMemoryAccountingEventLog,
)
from intergrax.runtime.execution.budget.consumption import consume_llm_call, consume_llm_token_usage
from intergrax.runtime.execution.budget.ledger import (
    ROOT_BUDGET_POOL_PARENT,
    create_execution_budget_ledger,
)
from intergrax.runtime.execution.budget.models import (
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
    ExecutionBudgetReservationError,
)
from intergrax.runtime.execution.budget.persistence import (
    RunBudgetLedgerSnapshotError,
    decode_run_budget_snapshot,
    encode_run_budget_snapshot,
)
from intergrax.runtime.execution.budget.step_usage import (
    build_step_runtime_answer,
    mark_step_usage,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _reserve(ledger, parent, **limits) -> object:
    execution_id = mint_execution_id()
    ledger.grant_child_budget(
        execution_id=execution_id,
        parent_execution_id=parent,
        decision=ChildBudgetAllocationDecision(
            mode=ExecutionBudgetAllocationMode.RESERVED,
            reservation_request=RunBudget(**limits),
        ),
    )
    return execution_id


def test_release_of_a_parent_with_an_active_child_is_refused_and_changes_nothing() -> None:
    ledger = create_execution_budget_ledger(RunBudget(max_tool_calls=10))
    parent = _reserve(ledger, ROOT_BUDGET_POOL_PARENT, max_tool_calls=10)
    child = _reserve(ledger, parent, max_tool_calls=10)
    before = ledger.export_snapshot(mint_attempt_id())
    with pytest.raises(ExecutionBudgetReservationError, match="child budget reservations"):
        ledger.release_child_budget(parent)
    assert ledger.export_snapshot(mint_attempt_id()).records == before.records
    assert ledger.snapshot_root_available().max_tool_calls == 0  # the limit is still held
    ledger.release_child_budget(child)
    ledger.release_child_budget(parent)
    assert ledger.snapshot_root_available().max_tool_calls == 10


_SCOPE = AccountingScope("tenant-a", "ws-a", "scope/p27")
_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_LIMITS = AccountingLimits(5, 100_000.0, 50.0, _NOW + timedelta(hours=1))


def _record_event(usages: list[list[object]]) -> AccountingEvent:
    return AccountingEvent(
        _SCOPE,
        "record",
        "p1",
        {
            "kind": ConsumptionKind.PROPOSAL_CALL.value,
            "usages": usages,
            "wall_seconds": None,
            "parallel_work": None,
            "tokens": 0.0,
            "monetary": None,
            "price_refs": [],
            "execution_id": "",
        },
    )


def _replay(usages: list[list[object]]) -> ExecutionAggregateAccounting:
    log = InMemoryAccountingEventLog()
    seed = ExecutionAggregateAccounting(prices=_NoPrices(), store=log)  # type: ignore[arg-type]
    seed.open_scope(_SCOPE, _LIMITS)
    log.append(_record_event(usages))
    return ExecutionAggregateAccounting(prices=_NoPrices(), store=log)  # type: ignore[arg-type]


class _NoPrices:
    def price_of(self, *_a: object, **_k: object) -> None:
        return None


@pytest.mark.parametrize("bad", [1.5, -1, True, "3", float("nan")])
def test_replay_refuses_a_corrupt_token_count_instead_of_truncating(bad: object) -> None:
    with pytest.raises(AggregateAccountingError, match="corrupt accounting record"):
        _replay([["m", bad, 2, ""]])


def test_replay_accepts_an_integral_float_token_count() -> None:
    owner = _replay([["m", 3.0, 2, ""]])
    (record,) = owner.records(_SCOPE)
    assert (record.usages[0].input_tokens, record.usages[0].output_tokens) == (3, 2)


def _snapshot_json() -> dict:
    ledger = create_execution_budget_ledger(RunBudget(max_total_tokens=100))
    return json.loads(encode_run_budget_snapshot(ledger.export_snapshot(mint_attempt_id())))


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("total_tokens", -1),
        ("total_tokens", True),
        ("wall_time_seconds", float("nan")),
        ("wall_time_seconds", float("inf")),
        ("wall_time_seconds", -1.0),
        ("wall_time_seconds", True),
    ],
)
def test_snapshot_decoder_refuses_nan_infinite_negative_and_boolean_totals(field: str, bad: object) -> None:
    payload = _snapshot_json()
    payload["root_shared_consumed"][field] = bad
    with pytest.raises(RunBudgetLedgerSnapshotError):
        decode_run_budget_snapshot(json.dumps(payload).encode())


def test_snapshot_decoder_still_accepts_a_valid_snapshot() -> None:
    decode_run_budget_snapshot(json.dumps(_snapshot_json()).encode())


class _Active:
    def __init__(self, ledger: object) -> None:
        self._ledger = ledger

    def __enter__(self) -> None:
        exec_id = mint_execution_id()
        self._identity = bind_active_execution_identity(
            run_id=mint_run_id(), attempt_id=mint_attempt_id(), execution_id=exec_id
        )
        self._budget = bind_root_execution_budget(execution_id=exec_id, ledger=self._ledger)  # type: ignore[arg-type]

    def __exit__(self, *_a: object) -> None:
        reset_active_execution_budget(self._budget)
        reset_active_execution_identity(self._identity)


def _answer(mark):
    return build_step_runtime_answer(run_id="r", answer="a", mark=mark)


def test_mixed_reported_and_unreported_calls_are_unknown_not_under_counted() -> None:
    with _Active(create_execution_budget_ledger(RunBudget())):
        mark = mark_step_usage()
        consume_llm_call()
        consume_llm_token_usage(input_tokens=10, output_tokens=5, total_tokens=15)
        consume_llm_call()  # second call never reported its tokens
        answer = _answer(mark)
    assert answer.stats.total_tokens is None
    assert "cost" not in answer.stats.extra


def test_duration_is_measured_for_a_known_step() -> None:
    with _Active(create_execution_budget_ledger(RunBudget())):
        mark = mark_step_usage()
        consume_llm_call()
        consume_llm_token_usage(input_tokens=1, output_tokens=1, total_tokens=2)
        answer = _answer(mark)
    assert answer.stats.total_tokens == 2
    assert isinstance(answer.stats.duration_ms, int) and answer.stats.duration_ms >= 0


@pytest.mark.asyncio
async def test_concurrent_steps_of_one_execution_do_not_share_usage() -> None:
    async def step(tokens: int, gate: asyncio.Event, other: asyncio.Event):
        mark = mark_step_usage()
        consume_llm_call()
        gate.set()
        await other.wait()  # both steps are in flight on the same execution
        consume_llm_token_usage(input_tokens=tokens, output_tokens=0, total_tokens=tokens)
        return _answer(mark).stats.total_tokens

    a, b = asyncio.Event(), asyncio.Event()
    with _Active(create_execution_budget_ledger(RunBudget())):
        results = await asyncio.gather(step(100, a, b), step(7, b, a))
    assert results == [100, 7]
