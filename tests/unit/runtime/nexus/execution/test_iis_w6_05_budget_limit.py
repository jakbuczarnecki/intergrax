# © Artur Czarnecki. All rights reserved.

"""IIS-W6-05 P1: an independent branch progresses only within the run budget while another waits."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_decision import HumanRequest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    require_active_execution_id,
)
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.consumption import consume_llm_call
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.execution.budget.models import ExecutionBudgetError
from intergrax.runtime.execution.request import ExecutionRequest
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.nexus.budget.budget_enforcer import BudgetExceededError
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]


def _node(node_id: str, *depends_on: str) -> ExecutionNode:
    return ExecutionNode(node_id=node_id, capability="echo.basic", depends_on=list(depends_on))


@pytest.mark.parametrize("budget_calls", [2, 3])
@pytest.mark.asyncio
async def test_independent_branch_stops_at_the_budget_limit_while_another_waits(
    monkeypatch: pytest.MonkeyPatch,
    budget_calls: int,
) -> None:
    spent: list[str] = []

    async def _execute(
        self: StrategyExecutionRouter,
        request: ExecutionRequest[RuntimeRequest, AgentExecutionResult],
    ) -> SimpleNamespace:
        runtime_request = request.input
        node_id = str(runtime_request.metadata["graph_node_id"])
        paused = node_id == "a"
        if not paused:
            consume_llm_call()
            spent.append(node_id)
        return SimpleNamespace(
            output=AgentExecutionResult(
                agent_id=runtime_request.agent_id,
                run_id=str(mint_run_id()),
                status=AgentExecutionStatus.NEEDS_INPUT if paused else AgentExecutionStatus.COMPLETED,
                summary="" if paused else "done",
                structured_data={} if paused else {"answer": "done"},
                human_request=HumanRequest(request_id="h1", prompt="approve") if paused else None,
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    registry = AgentRegistry()
    registry.register(EchoAgent())
    executor = GraphExecutor(registry)
    # "a" waits for a human and holds "b"; the chain c -> d -> e is independent of both.
    graph = ExecutionGraph(
        graph_id="g1",
        task_id="task1",
        nodes=[_node("a"), _node("b", "a"), _node("c"), _node("d", "c"), _node("e", "d")],
    )
    task = Task(tenant_id="t1", user_id="u1", message="branch", context=TaskContext(capability="echo.basic"))
    ledger = create_execution_budget_ledger(RunBudget(max_llm_calls=budget_calls))

    class _GraphDelegate:
        async def execute(self, _request: object) -> None:
            token = None
            if peek_active_execution_budget() is None:
                token = bind_root_execution_budget(execution_id=require_active_execution_id(), ledger=ledger)
            try:
                await executor.execute(graph, task)
            finally:
                if token is not None:
                    reset_active_execution_budget(token)

    async def _run() -> None:
        await ExecutionBoundary(
            _GraphDelegate(),
            identity=ExecutionIdentityBinding(
                run_id=mint_run_id(),
                attempt_id=mint_attempt_id(),
                execution_id=mint_execution_id(),
            ),
            authority=ParentExecutionAuthority.unknown(),
        ).execute(None)

    within = budget_calls >= 3
    if within:
        await _run()
    else:
        with pytest.raises((BudgetExceededError, ExecutionBudgetError)):
            await _run()

    assert spent == (["c", "d", "e"] if within else ["c", "d"])
    assert ledger.snapshot_root_available().max_llm_calls == 0
    assert (graph.node_by_id("e").status is ExecutionNodeStatus.COMPLETED) is within
    assert graph.node_by_id("a").metadata["governance_pause"] is True
    assert graph.node_by_id("b").status is ExecutionNodeStatus.PENDING
    assert graph.node_by_id("b").execution_result is None
