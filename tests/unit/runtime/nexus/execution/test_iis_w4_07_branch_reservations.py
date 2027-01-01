# © Artur Czarnecki. All rights reserved.

"""IIS-W4-07 P2/N2: parallel graph branches hold bounded reservations of one run ledger."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.delegation import DelegationSpec
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.consumption import consume_llm_call
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.execution.request import ExecutionRequest
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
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

_NODE_CALLS = 2


def _node(node_id: str) -> ExecutionNode:
    return ExecutionNode(
        node_id=node_id,
        agent_id="echo",
        capability="echo.basic",
        delegation=DelegationSpec(child_agent_id="echo", max_llm_calls=_NODE_CALLS),
    )


@pytest.mark.parametrize(
    ("root_calls", "admitted"),
    [
        (20, 2),
        # The pool holds one reservation only: the sibling is refused, never run unreserved.
        (3, 1),
    ],
)
@pytest.mark.asyncio
async def test_parallel_branches_reserve_before_running_and_conserve_the_pool(
    monkeypatch: pytest.MonkeyPatch,
    root_calls: int,
    admitted: int,
) -> None:
    ledger = create_execution_budget_ledger(RunBudget(max_llm_calls=root_calls))
    ran: list[str] = []
    available: list[int | None] = []
    all_admitted = asyncio.Event()

    async def _execute(
        self: StrategyExecutionRouter,
        request: ExecutionRequest[RuntimeRequest, AgentExecutionResult],
    ) -> SimpleNamespace:
        runtime_request = request.input
        ran.append(str(runtime_request.metadata["graph_node_id"]))
        if len(ran) == admitted:
            all_admitted.set()
        # Every admitted branch is in flight at once before any of them spends or ends.
        await asyncio.wait_for(all_admitted.wait(), timeout=10)
        available.append(ledger.snapshot_root_available().max_llm_calls)
        await asyncio.sleep(0)
        consume_llm_call()
        return SimpleNamespace(
            output=AgentExecutionResult(
                agent_id=runtime_request.agent_id,
                run_id=str(mint_run_id()),
                status=AgentExecutionStatus.COMPLETED,
                summary="done",
                structured_data={"answer": "done"},
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    registry = AgentRegistry()
    registry.register(EchoAgent())
    executor = GraphExecutor(registry)
    graph = ExecutionGraph(graph_id="g1", task_id="task1", nodes=[_node("x"), _node("y")])
    task = Task(tenant_id="t1", user_id="u1", message="fan out", context=TaskContext(capability="echo.basic"))
    graph.task_id = task.task_id

    class _GraphDelegate:
        async def execute(self, _request: object) -> None:
            execution_id = mint_execution_id()
            token = bind_root_execution_budget(execution_id=execution_id, ledger=ledger)
            try:
                await executor.execute(graph, task)
            finally:
                reset_active_execution_budget(token)

    await ExecutionBoundary(
        _GraphDelegate(),
        identity=ExecutionIdentityBinding(
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
        authority=ParentExecutionAuthority.unknown(),
    ).execute(None)

    assert len(ran) == admitted
    assert available == [root_calls - admitted * _NODE_CALLS] * admitted
    statuses = [graph.node_by_id(node_id).status for node_id in ("x", "y")]
    assert statuses.count(ExecutionNodeStatus.COMPLETED) == admitted
    assert statuses.count(ExecutionNodeStatus.FAILED) == 2 - admitted
    # Settlement: only the calls really spent are gone from the one run pool.
    assert ledger.snapshot_root_available().max_llm_calls == root_calls - admitted
