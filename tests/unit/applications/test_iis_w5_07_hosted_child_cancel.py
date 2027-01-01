# © Artur Czarnecki. All rights reserved.

"""IIS-W5-07: cancelling a hosted child that already spent keeps the cost and admits nothing more."""

from __future__ import annotations

import asyncio
from functools import partial
from pathlib import Path
from typing import Protocol, runtime_checkable

import pytest
from intergrax.applications._shared import harness_host_runtime
from intergrax.contracts.agent_step import StepOutput
from intergrax.contracts.execution_identity import ExecutionId
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.llm.messages import ChatMessage
from intergrax.runtime.execution.active_execution_budget import require_active_execution_budget
from intergrax.runtime.execution.budget.aggregate_accounting import ModelPrice, StaticPriceSource
from intergrax.runtime.execution.budget.ledger import (
    BudgetUsageTotals,
    ExecutionBudgetError,
    ExecutionBudgetLedger,
    ExecutionBudgetReservationError,
)
from intergrax.runtime.execution.budget.run_budget_ledger_selection import (
    ENV_RUN_BUDGET_LEDGER_DB,
    compose_configured_run_budget_ledger_factory,
)
from testing_support.application_environment_test_support import stub_environment_llm_adapter
from tests.unit.applications.iis_hosted_run_support import (
    ECHO,
    PROBE,
    PlannerAdapter,
    Visits,
    delegated_task,
    host,
)

pytestmark = pytest.mark.unit

_LIMIT = 1_000_000
# One scripted call: 10 prompt tokens at 1.0 and 10 completion tokens at 2.0 per thousand.
_SPENT = 30_000
_PRICES = StaticPriceSource({"fake": ModelPrice(price_ref="t", input_per_1k=1.0, output_per_1k=2.0)})


@runtime_checkable
class _CostTotals(Protocol):
    def cost_consumed_micros(self) -> int | None: ...


@pytest.mark.asyncio
async def test_a_cancelled_child_keeps_its_cost_and_gets_no_more_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_environment_llm_adapter(monkeypatch)
    monkeypatch.setenv(ENV_RUN_BUDGET_LEDGER_DB, str(tmp_path / "ledger.db"))
    # No environment profile field declares a money limit, so the host's ledger factory gets it here.
    monkeypatch.setattr(
        harness_host_runtime,
        "compose_configured_run_budget_ledger_factory",
        partial(compose_configured_run_budget_ledger_factory, cost_limit_micros=_LIMIT, prices=_PRICES),
    )
    visits = Visits()
    adapter = PlannerAdapter()
    spent = asyncio.Event()
    child: list[tuple[ExecutionBudgetLedger, ExecutionId]] = []

    async def spend_then_hang(ctx: RuntimeExecutionContext) -> StepOutput | None:
        budget = require_active_execution_budget()
        child.append((budget.ledger, budget.execution_id))
        adapter.generate_messages([ChatMessage(role="user", content="work")])
        spent.set()
        await asyncio.Event().wait()
        return None

    visits.acts[ECHO] = spend_then_hang
    hosted = host(tmp_path, visits=visits, delegates=True, adapter=adapter)
    try:
        running = asyncio.create_task(hosted.runtime.execution.execute(delegated_task()))
        await asyncio.wait_for(spent.wait(), timeout=30)
        [(ledger, child_id)] = child
        assert isinstance(ledger, _CostTotals)
        assert ledger.cost_consumed_micros() == _SPENT
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running

        root_id = visits.of(ECHO).parent_execution_id
        assert root_id is not None
        assert ledger.cost_consumed_micros() == _SPENT
        assert ledger.cost_available_micros(root_id) == _LIMIT - _SPENT
        with pytest.raises(ExecutionBudgetReservationError, match="already released"):
            ledger.release_child_budget(child_id)
        with pytest.raises((ExecutionBudgetError, ExecutionBudgetReservationError)):
            ledger.consume_budget(child_id, BudgetUsageTotals(llm_calls=1))
        assert [visit.agent_id for visit in visits.entries if visit.agent_id == PROBE] == []
    finally:
        hosted.runtime.close()
