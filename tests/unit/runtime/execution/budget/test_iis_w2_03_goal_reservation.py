# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Goal run: reservation before child admission, conserved on settlement (IIS-W2-03 P3, IIS-W5-07 P2)."""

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
from intergrax.runtime.execution.budget.models import BudgetUsageTotals
from intergrax.runtime.execution.child import ChildExecutionRunner
from intergrax.runtime.execution.runtime import (
    ExecutionRuntime,
    RootExecutionOptions,
    resolve_root_execution_context,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_GOAL = GoalRevisionRef(goal_id=AcceptedGoalId("goal_" + "a" * 32), revision=1, digest="sha256:" + "a" * 64)


class _Delegate:
    def __init__(self, work: Callable[[], Awaitable[None]]) -> None:
        self._work = work

    async def execute(self, request: str) -> str:
        await self._work()
        return request


class _Admission:
    """Records what the run pool had left at the moment the child was admitted."""

    def __init__(self, *, refuse: bool) -> None:
        self._refuse = refuse
        self.available: list[int | None] = []

    async def admit(self, request: str) -> None:
        self.available.append(_budget().ledger.snapshot_root_available().max_tool_calls)
        if self._refuse:
            raise PermissionError("admission refused")


def _budget() -> ActiveExecutionBudgetState:
    state = peek_active_execution_budget()
    assert state is not None
    return state


async def _run_goal_root(work: Callable[[], Awaitable[None]]) -> None:
    runtime = ExecutionRuntime[str, str](_Delegate(work), run_budget=RunBudget(max_tool_calls=5), goal_ref=_GOAL)
    await runtime.execute(
        "root",
        resolve_root_execution_context(
            RootExecutionOptions(authority=ParentExecutionAuthority.scoped(("read",))),
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("refuse", [False, True])
async def test_reservation_precedes_child_admission_and_settles_to_consumption(refuse: bool) -> None:
    admission = _Admission(refuse=refuse)
    held: list[int | None] = []
    after: list[int | None] = []

    async def child() -> None:
        assert peek_active_goal_ref() == _GOAL
        state = _budget()
        state.ledger.consume_budget(state.execution_id, BudgetUsageTotals(tool_calls=1))
        held.append(state.ledger.snapshot_reservation_remaining(state.execution_id).max_tool_calls)

    async def root() -> None:
        run = ChildExecutionRunner[str, str]().execute(
            request="child",
            delegate=_Delegate(child),
            admission_hooks=(admission,),
            requested_budget=RunBudget(max_tool_calls=3),
        )
        if refuse:
            with pytest.raises(PermissionError):
                await run
        else:
            await run
        after.append(_budget().ledger.snapshot_root_available().max_tool_calls)

    await _run_goal_root(root)

    # 3 of 5 are already held when admission decides.
    assert admission.available == [2]
    assert held == ([] if refuse else [2])
    # Settlement returns the unused hold once; only real consumption stays missing.
    assert after == [5 if refuse else 4]
