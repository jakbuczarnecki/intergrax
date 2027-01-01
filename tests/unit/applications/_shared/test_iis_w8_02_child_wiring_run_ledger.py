# © Artur Czarnecki. All rights reserved.

"""IIS-W8-02: children of a production wiring are charged to the active run, not to its own ledger."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import pytest
from intergrax.applications._shared.production_catalog_tool_child_execution_wiring import (
    build_production_catalog_tool_child_execution_port,
)
from intergrax.applications._shared.production_delegated_subtask_child_execution_wiring import (
    build_production_delegated_subtask_child_execution_port,
)
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_bound_catalog_tool_invocation import (
    ExecutionBoundCatalogToolInvokeRequest,
)
from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.contracts.tool_execution_outcome import ToolExecutionResult
from intergrax.runtime.execution.active_execution_budget import peek_active_execution_budget
from intergrax.runtime.execution.budget.models import BudgetUsageTotals
from intergrax.runtime.execution.catalog_tool_child_work_port import CatalogToolChildInvokeWork
from intergrax.runtime.execution.runtime import (
    ExecutionRuntime,
    RootExecutionOptions,
    resolve_root_execution_context,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.task.task import Task, TaskContext
from pydantic import BaseModel

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_OWN_LIMIT = RunBudget(max_tool_calls=100)


class _Payload(BaseModel):
    value: str = "x"


def _spend_one_tool_call() -> None:
    state = peek_active_execution_budget()
    assert state is not None
    state.ledger.consume_budget(state.execution_id, BudgetUsageTotals(tool_calls=1))


class _SpendingInvoker:
    caller_agent_id = "agent-child"

    def invoke(self, request: ExecutionBoundCatalogToolInvokeRequest) -> ToolExecutionResult[BaseModel]:
        _spend_one_tool_call()
        return ToolExecutionResult.ok(_Payload(value=request.tool_id))


def _catalog_work() -> CatalogToolChildInvokeWork:
    task = Task(
        task_id=mint_task_id(),
        tenant_id="t1",
        user_id="u1",
        message="child",
        context=TaskContext(capability="child.cap"),
        agent_id="agent-child",
    )
    return CatalogToolChildInvokeWork(
        invoke_request=ExecutionBoundCatalogToolInvokeRequest(
            tool_id="child.ok",
            input=_Payload(),
            tenant_id="t1",
            task_id=str(task.task_id),
            run_id=str(mint_run_id()),
            agent_id="agent-child",
            step_id="step-1",
        ),
        governed_task=task,
        catalog_invoker=_SpendingInvoker(),
        tool_id="child.ok",
        step_id="step-1",
        side_effects=False,
        caller=RequestIdentity(tenant_id="t1", user_id="u1", principal_type=PrincipalType.USER, auth_subject="u1"),
        resolved_agent_id="agent-child",
    )


class _SpendingSpecialist:
    async def execute(self, request: str) -> str:
        _spend_one_tool_call()
        return request


async def _catalog_child() -> None:
    port = build_production_catalog_tool_child_execution_port(run_budget=_OWN_LIMIT)
    await port.execute(work=_catalog_work())


async def _delegated_child() -> None:
    port = build_production_delegated_subtask_child_execution_port(run_budget=_OWN_LIMIT).port()
    await port.execute_child(request="child", delegate=_SpendingSpecialist())


@pytest.mark.asyncio
@pytest.mark.parametrize("child", [_catalog_child, _delegated_child], ids=["catalog-tool", "delegated-subtask"])
async def test_wired_child_inside_a_run_is_charged_to_the_run(child: Callable[[], Awaitable[None]]) -> None:
    remaining: list[int | None] = []

    class _Root:
        async def execute(self, request: str) -> str:
            await child()
            state = peek_active_execution_budget()
            assert state is not None
            remaining.append(state.ledger.snapshot_root_available().max_tool_calls)
            return request

    runtime = ExecutionRuntime[str, str](_Root(), run_budget=RunBudget(max_tool_calls=3))
    await runtime.execute(
        "root",
        resolve_root_execution_context(
            RootExecutionOptions(authority=ParentExecutionAuthority.scoped(("read",))),
        ),
    )

    assert remaining == [2]
