# © Artur Czarnecki. All rights reserved.

"""IIS-W2-02 / IIS-W4-02: a child without an admitted parent authority never runs."""

from __future__ import annotations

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
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.execution.child import ChildExecutionRunner
from intergrax.runtime.nexus.budget.budget_models import RunBudget

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _Delegate:
    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, request: str) -> str:
        self.calls += 1
        return request


@pytest.mark.asyncio
async def test_child_without_admitted_parent_authority_never_reaches_the_delegate() -> None:
    # Identity and budget are in place, only the admission that binds authority was skipped.
    execution_id = mint_execution_id()
    ledger = create_execution_budget_ledger(RunBudget(max_tool_calls=3))
    identity = bind_active_execution_identity(
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=execution_id,
    )
    budget = bind_root_execution_budget(execution_id=execution_id, ledger=ledger)
    delegate = _Delegate()
    try:
        with pytest.raises(RuntimeError, match="active execution authority required"):
            await ChildExecutionRunner[str, str]().execute(request="child", delegate=delegate)
    finally:
        reset_active_execution_budget(budget)
        reset_active_execution_identity(identity)

    assert delegate.calls == 0
