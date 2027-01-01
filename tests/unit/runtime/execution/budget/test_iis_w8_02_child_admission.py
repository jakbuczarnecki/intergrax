# © Artur Czarnecki. All rights reserved.

"""IIS-W8-02: the child path holds the required reservation before the delegate starts."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import pytest
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.runtime.execution.active_execution_budget import (
    ActiveExecutionBudgetState,
    peek_active_execution_budget,
)
from intergrax.runtime.execution.budget.models import (
    BudgetUsageTotals,
    ChildBudgetAllocationContext,
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
    ExecutionBudgetReservationError,
)
from intergrax.runtime.execution.child import ChildExecutionRunner
from intergrax.runtime.execution.runtime import (
    ExecutionRuntime,
    RootExecutionOptions,
    resolve_root_execution_context,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget

pytestmark = pytest.mark.unit


class _Delegate:
    def __init__(self, work: Callable[[], Awaitable[None]] | None = None) -> None:
        self._work = work
        self.calls = 0

    async def execute(self, request: str) -> str:
        self.calls += 1
        if self._work is not None:
            await self._work()
        return request


class _ReservedWithoutBound:
    """A required reservation that names no amount."""

    def __init__(self, request: RunBudget | None) -> None:
        self._request = request

    def resolve_child_budget(self, context: ChildBudgetAllocationContext) -> ChildBudgetAllocationDecision:
        return ChildBudgetAllocationDecision(
            mode=ExecutionBudgetAllocationMode.RESERVED,
            reservation_request=self._request,
        )


def _budget() -> ActiveExecutionBudgetState:
    state = peek_active_execution_budget()
    assert state is not None
    return state


async def _run_root(work: Callable[[], Awaitable[None]]) -> None:
    runtime = ExecutionRuntime[str, str](_Delegate(work), run_budget=RunBudget(max_tool_calls=10))
    await runtime.execute(
        "root",
        resolve_root_execution_context(
            RootExecutionOptions(authority=ParentExecutionAuthority.scoped(("read",))),
        ),
    )


@pytest.mark.asyncio
async def test_reservation_is_held_when_the_child_starts_and_settles_into_the_parent() -> None:
    async def child() -> None:
        state = _budget()
        assert state.mode is ExecutionBudgetAllocationMode.RESERVED
        assert state.ledger.snapshot_reservation_remaining(state.execution_id).max_tool_calls == 4
        assert state.ledger.snapshot_root_available().max_tool_calls == 6
        state.ledger.consume_budget(state.execution_id, BudgetUsageTotals(tool_calls=3))

    delegate = _Delegate(child)

    async def root() -> None:
        await ChildExecutionRunner[str, str]().execute(
            request="child",
            delegate=delegate,
            requested_budget=RunBudget(max_tool_calls=4),
        )
        # The unused part returns, the used part stays charged.
        assert _budget().ledger.snapshot_root_available().max_tool_calls == 7

    await _run_root(root)

    assert delegate.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("request_", [None, RunBudget()], ids=["no-request", "empty-request"])
async def test_child_requiring_an_unbounded_reservation_is_refused(request_: RunBudget | None) -> None:
    delegate = _Delegate()

    async def root() -> None:
        with pytest.raises(ExecutionBudgetReservationError):
            await ChildExecutionRunner[str, str](budget_policy=_ReservedWithoutBound(request_)).execute(
                request="child",
                delegate=delegate,
            )
        assert _budget().ledger.snapshot_root_available().max_tool_calls == 10

    await _run_root(root)

    assert delegate.calls == 0


@pytest.mark.asyncio
async def test_child_whose_reservation_does_not_fit_is_refused_while_a_sibling_holds_it() -> None:
    held = asyncio.Event()
    release = asyncio.Event()
    refused = _Delegate()

    async def holder() -> None:
        held.set()
        await release.wait()

    async def root() -> None:
        sibling = asyncio.create_task(
            ChildExecutionRunner[str, str]().execute(
                request="holder",
                delegate=_Delegate(holder),
                requested_budget=RunBudget(max_tool_calls=8),
            )
        )
        await asyncio.wait_for(held.wait(), 10)
        try:
            with pytest.raises(ExecutionBudgetReservationError):
                await ChildExecutionRunner[str, str]().execute(
                    request="second",
                    delegate=refused,
                    requested_budget=RunBudget(max_tool_calls=3),
                )
        finally:
            release.set()
            await sibling
        assert _budget().ledger.snapshot_root_available().max_tool_calls == 10

    await _run_root(root)

    assert refused.calls == 0
