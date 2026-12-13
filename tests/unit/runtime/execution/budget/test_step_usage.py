# © Artur Czarnecki. All rights reserved.

"""Per-step usage of an ACP cognitive step is the ledger difference (ECS-S5-42-P12)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from intergrax.agents.authoring import cognitive_step_runtime
from intergrax.agents.authoring.step_outcome import StepOutcome
from intergrax.contracts.agent_step import AgentStep
from intergrax.contracts.execution_budget_ledger_port import ExecutionBudgetConsumptionReaderPort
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
from intergrax.runtime.execution.budget.consumption import (
    consume_llm_call,
    consume_llm_token_usage,
)
from intergrax.runtime.execution.budget.ledger import (
    InMemoryExecutionBudgetLedger,
    create_execution_budget_ledger,
)
from intergrax.runtime.execution.budget.models import (
    BudgetUsageTotals,
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
)
from intergrax.runtime.nexus.agents import acp_uaep_shim
from intergrax.runtime.nexus.budget.budget_models import RunBudget

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TWINS = [cognitive_step_runtime, acp_uaep_shim]


@contextmanager
def _active(ledger: object, execution_id: object = None) -> Iterator[object]:
    exec_id = execution_id or mint_execution_id()
    identity = bind_active_execution_identity(run_id=mint_run_id(), attempt_id=mint_attempt_id(), execution_id=exec_id)
    budget = bind_root_execution_budget(execution_id=exec_id, ledger=ledger)  # type: ignore[arg-type]
    try:
        yield exec_id
    finally:
        reset_active_execution_budget(budget)
        reset_active_execution_identity(identity)


def _call(tokens_in: int | None, tokens_out: int = 0) -> None:
    """One model call as ``LLMAdapterUsageLog`` charges it (tokens None: none charged)."""
    consume_llm_call()
    if tokens_in is not None:
        consume_llm_token_usage(
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            total_tokens=tokens_in + tokens_out,
        )


class _Agent:
    def __init__(self, *calls: tuple[int | None, int]) -> None:
        self._calls = calls

    async def on_next_step(self, step_ctx: object) -> StepOutcome:
        for tokens_in, tokens_out in self._calls:
            _call(tokens_in, tokens_out)
        await asyncio.sleep(0)
        return StepOutcome.complete({"summary": "ok"})


async def _step(module: object, monkeypatch: pytest.MonkeyPatch, agent: _Agent):
    exec_ctx = SimpleNamespace(run_id="run_x", metadata={})
    monkeypatch.setattr(module, "build_step_context_from_uaep", lambda *_a, **_k: SimpleNamespace(state_snapshot={}))
    await module.execute_cognitive_step_via_acp(  # type: ignore[attr-defined]
        agent, AgentStep(step_id="s", step_name="s", step_index=0), exec_ctx
    )
    return exec_ctx.metadata["runtime_answer"]


def _ledger() -> InMemoryExecutionBudgetLedger:
    return create_execution_budget_ledger(RunBudget())


@pytest.mark.asyncio
@pytest.mark.parametrize("module", _TWINS)
async def test_known_tokens_reported_exactly(module, monkeypatch) -> None:
    with _active(_ledger()):
        answer = await _step(module, monkeypatch, _Agent((10, 5), (7, 3)))
    assert (answer.stats.input_tokens, answer.stats.output_tokens) == (17, 8)
    assert answer.stats.total_tokens == 25
    assert answer.stats.extra["cost"] == 25.0


@pytest.mark.asyncio
@pytest.mark.parametrize("module", _TWINS)
async def test_measured_zero_without_model_call(module, monkeypatch) -> None:
    with _active(_ledger()):
        answer = await _step(module, monkeypatch, _Agent())
    assert answer.stats.total_tokens == 0
    assert answer.stats.extra["cost"] == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("module", _TWINS)
async def test_no_active_execution_is_unknown(module, monkeypatch) -> None:
    answer = await _step(module, monkeypatch, _Agent())
    assert answer.stats.total_tokens is None
    assert "cost" not in answer.stats.extra


@pytest.mark.asyncio
@pytest.mark.parametrize("module", _TWINS)
async def test_ledger_without_read_capability_is_unknown(module, monkeypatch) -> None:
    class _NoRead:
        def __init__(self) -> None:
            self._inner = _ledger()

        def ensure_shared_participant(self, *a, **k):
            return self._inner.ensure_shared_participant(*a, **k)

        def consume_budget(self, *a, **k):
            return self._inner.consume_budget(*a, **k)

    assert not isinstance(_NoRead(), ExecutionBudgetConsumptionReaderPort)
    with _active(_NoRead()):
        answer = await _step(module, monkeypatch, _Agent((4, 1)))
    assert answer.stats.total_tokens is None
    assert "cost" not in answer.stats.extra


@pytest.mark.asyncio
@pytest.mark.parametrize("module", _TWINS)
async def test_call_without_token_usage_is_unknown_not_zero(module, monkeypatch) -> None:
    with _active(_ledger()):
        answer = await _step(module, monkeypatch, _Agent((None, 0)))
    assert answer.stats.total_tokens is None
    assert "cost" not in answer.stats.extra


@pytest.mark.asyncio
@pytest.mark.parametrize("module", _TWINS)
async def test_sequential_steps_report_only_their_own(module, monkeypatch) -> None:
    with _active(_ledger()):
        first = await _step(module, monkeypatch, _Agent((10, 0)))
        second = await _step(module, monkeypatch, _Agent((3, 1)))
        idle = await _step(module, monkeypatch, _Agent())
    assert first.stats.total_tokens == 10
    assert second.stats.total_tokens == 4
    assert idle.stats.total_tokens == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("module", _TWINS)
async def test_concurrent_siblings_on_one_ledger_do_not_mix(module, monkeypatch) -> None:
    ledger = _ledger()

    async def sibling(tokens: int) -> int | None:
        with _active(ledger):
            answer = await _step(module, monkeypatch, _Agent((tokens, 0), (tokens, 0)))
            return answer.stats.total_tokens

    results = await asyncio.gather(sibling(100), sibling(7))
    assert results == [200, 14]


def test_reader_reports_zero_for_unregistered_and_none_for_reserved() -> None:
    ledger = _ledger()
    assert ledger.read_execution_consumed(mint_execution_id()) == BudgetUsageTotals()
    child = mint_execution_id()
    ledger.grant_child_budget(
        execution_id=child,
        parent_execution_id=mint_execution_id(),
        decision=ChildBudgetAllocationDecision(
            mode=ExecutionBudgetAllocationMode.RESERVED,
            reservation_request=RunBudget(max_total_tokens=100),
        ),
    )
    assert ledger.read_execution_consumed(child) is None


def test_reader_changes_no_accounting() -> None:
    ledger = _ledger()
    exec_id = mint_execution_id()
    with _active(ledger, exec_id):
        _call(5, 5)
    before = ledger.export_snapshot(mint_attempt_id())
    first = ledger.read_execution_consumed(exec_id)
    second = ledger.read_execution_consumed(exec_id)
    assert first == second
    assert first is not None and first.total_tokens == 10 and first.llm_calls == 1
    assert ledger.export_snapshot(mint_attempt_id()).records == before.records
