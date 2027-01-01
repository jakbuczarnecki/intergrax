# © Artur Czarnecki. All rights reserved.

"""IIS-W4-01: an assigned agent must declare the capability its own step names."""

from __future__ import annotations

import pytest
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    require_active_execution_id,
)
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.nexus.agent_router import AgentRouter, AgentRoutingError
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit


def _registry() -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    return registry


def _task(capability: str = "echo.basic") -> Task:
    return Task(tenant_id="t1", user_id="u1", message="assign", context=TaskContext(capability=capability))


async def _run(node: ExecutionNode, task: Task) -> ExecutionNode:
    executor = GraphExecutor(_registry())
    graph = ExecutionGraph(graph_id="g1", task_id="task1", nodes=[node])

    class _Delegate:
        async def execute(self, _request: object) -> object:
            token = bind_root_execution_budget(
                execution_id=require_active_execution_id(),
                ledger=create_execution_budget_ledger(None),
            )
            try:
                return await executor.execute(graph, task)
            finally:
                reset_active_execution_budget(token)

    await ExecutionBoundary(
        _Delegate(),
        identity=ExecutionIdentityBinding(
            run_id=mint_run_id(), attempt_id=mint_attempt_id(), execution_id=mint_execution_id()
        ),
        authority=ParentExecutionAuthority.unknown(),
    ).execute(None)
    return graph.nodes[0]


def test_router_refuses_an_assigned_agent_without_the_required_capability() -> None:
    router = AgentRouter(_registry(), production_mode=False)
    task = _task("echo.review").model_copy(update={"agent_id": "echo"})

    with pytest.raises(AgentRoutingError) as refused:
        router.route(task, required_capability="echo.review")

    assert refused.value.reason_code == "requested_agent_not_qualified"
    assert router.route(task) is not None


@pytest.mark.asyncio
async def test_unqualified_assigned_agent_never_runs_the_node() -> None:
    node = await _run(ExecutionNode(node_id="n1", agent_id="echo", capability="echo.review"), _task())

    assert node.status is ExecutionNodeStatus.FAILED
    assert node.execution_result is not None
    assert "does not declare the required capability" in str(node.execution_result.model_dump())


@pytest.mark.asyncio
async def test_inherited_task_capability_is_not_checked_again() -> None:
    node = await _run(
        ExecutionNode(node_id="n1", agent_id="echo", capability="echo.review"),
        _task("echo.review"),
    )

    assert node.status is ExecutionNodeStatus.COMPLETED
