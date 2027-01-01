# © Artur Czarnecki. All rights reserved.

"""IIS-W2-03: a goal-bound child cannot get or spend budget the run no longer has."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import pytest
from intergrax.contracts.accepted_goal import AcceptedGoalId, GoalRevisionRef
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.runtime.execution.active_execution_budget import (
    ActiveExecutionBudgetState,
    peek_active_execution_budget,
)
from intergrax.runtime.execution.authority.goal_binding import peek_active_goal_ref
from intergrax.runtime.execution.budget.models import (
    BudgetUsageTotals,
    ExecutionBudgetError,
    ExecutionBudgetReservationError,
)
from intergrax.runtime.execution.child import ChildExecutionRunner
from intergrax.runtime.execution.runtime import (
    ExecutionRuntime,
    RootExecutionOptions,
    resolve_root_execution_context,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_GOAL = GoalRevisionRef(goal_id=AcceptedGoalId("goal_" + "a" * 32), revision=1, digest="sha256:" + "a" * 64)
_ONE_CALL = BudgetUsageTotals(tool_calls=1)


class _Delegate:
    def __init__(self, work: Callable[[], Awaitable[None]] | None = None) -> None:
        self._work = work
        self.calls = 0

    async def execute(self, request: str) -> str:
        self.calls += 1
        if self._work is not None:
            await self._work()
        return request


def _budget() -> ActiveExecutionBudgetState:
    state = peek_active_execution_budget()
    assert state is not None
    return state


async def _run_goal_root(work: Callable[[], Awaitable[None]], *, tool_calls: int) -> None:
    runtime = ExecutionRuntime[str, str](
        _Delegate(work),
        run_budget=RunBudget(max_tool_calls=tool_calls),
        goal_ref=_GOAL,
    )
    await runtime.execute(
        "root",
        resolve_root_execution_context(
            RootExecutionOptions(authority=ParentExecutionAuthority.scoped(("read",))),
        ),
    )


def _spend_the_only_call() -> None:
    state = _budget()
    state.ledger.consume_budget(state.execution_id, _ONE_CALL)
    assert state.ledger.snapshot_root_available().max_tool_calls == 0


@pytest.mark.asyncio
async def test_goal_bound_child_asking_for_spent_budget_is_refused_before_the_delegate() -> None:
    delegate = _Delegate()

    async def root() -> None:
        _spend_the_only_call()
        before = _budget().ledger.snapshot_root_available()
        with pytest.raises(ExecutionBudgetReservationError):
            await ChildExecutionRunner[str, str]().execute(
                request="child",
                delegate=delegate,
                requested_budget=RunBudget(max_tool_calls=1),
            )
        assert _budget().ledger.snapshot_root_available() == before

    await _run_goal_root(root, tool_calls=1)

    assert delegate.calls == 0


@pytest.mark.asyncio
async def test_admitted_goal_bound_child_is_rechecked_for_every_new_effect() -> None:
    seen: list[GoalRevisionRef | None] = []

    async def child() -> None:
        seen.append(peek_active_goal_ref())
        state = _budget()
        state.ledger.consume_budget(state.execution_id, _ONE_CALL)
        with pytest.raises(ExecutionBudgetError):
            state.ledger.consume_budget(state.execution_id, _ONE_CALL)
        assert state.ledger.snapshot_root_available().max_tool_calls == 0

    async def root() -> None:
        await ChildExecutionRunner[str, str]().execute(request="child", delegate=_Delegate(child))

    await _run_goal_root(root, tool_calls=1)

    assert seen == [_GOAL]


@pytest.mark.asyncio
async def test_goal_bound_child_of_an_exhausted_run_cannot_spend() -> None:
    async def child() -> None:
        state = _budget()
        with pytest.raises(ExecutionBudgetError):
            state.ledger.consume_budget(state.execution_id, _ONE_CALL)
        assert state.ledger.snapshot_root_available().max_tool_calls == 0

    delegate = _Delegate(child)

    async def root() -> None:
        _spend_the_only_call()
        await ChildExecutionRunner[str, str]().execute(request="child", delegate=delegate)

    await _run_goal_root(root, tool_calls=1)

    assert delegate.calls == 1
