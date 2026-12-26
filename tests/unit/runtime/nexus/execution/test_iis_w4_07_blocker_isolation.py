# © Artur Czarnecki. All rights reserved.

"""IIS-W4-07: a blocked branch stops only its dependents; independent work continues."""

from __future__ import annotations

import asyncio

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    require_active_execution_id,
)
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.nexus.execution.execution_graph import (
    BLOCKED_BY_FAILED_DEPENDENCY,
    BLOCKED_BY_PAUSED_DEPENDENCY,
    GOVERNANCE_PAUSE_NODE_KEY,
    NODE_BLOCKED_METADATA_KEY,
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
    return ExecutionNode(node_id=node_id, agent_id="echo", capability="echo.basic", depends_on=list(depends_on))


def _graph(*nodes: ExecutionNode) -> ExecutionGraph:
    return ExecutionGraph(graph_id="g1", task_id="task1", nodes=list(nodes))


def _task() -> Task:
    return Task(tenant_id="t1", user_id="u1", message="isolate", context=TaskContext(capability="echo.basic"))


async def _run(graph: ExecutionGraph, task: Task, **limits: int):
    registry = AgentRegistry()
    registry.register(EchoAgent())
    executor = GraphExecutor(registry, **limits)

    class _GraphDelegate:
        async def execute(self, _request: object) -> object:
            token = None
            if peek_active_execution_budget() is None:
                token = bind_root_execution_budget(
                    execution_id=require_active_execution_id(),
                    ledger=create_execution_budget_ledger(None),
                )
            try:
                return await executor.execute(graph, task)
            finally:
                if token is not None:
                    reset_active_execution_budget(token)

    return await ExecutionBoundary(
        _GraphDelegate(),
        identity=ExecutionIdentityBinding(
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
        authority=ParentExecutionAuthority.unknown(),
    ).execute(None)


def _stub_nodes(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: dict[str, AgentExecutionStatus] | None = None,
) -> list[str]:
    """Replace node execution; record start order; ``outcomes`` overrides COMPLETED."""
    ran: list[str] = []
    statuses = outcomes or {}

    async def _fake_execute_node(self, graph, task, node, prior_outputs, **kwargs):  # type: ignore[no-untyped-def]
        ran.append(node.node_id)
        await asyncio.sleep(0)
        status = statuses.get(node.node_id, AgentExecutionStatus.COMPLETED)
        execution = AgentExecutionResult(agent_id="echo", run_id="run", status=status, summary=node.node_id)
        node.execution_result = execution
        if status is AgentExecutionStatus.NEEDS_INPUT:
            node.status = ExecutionNodeStatus.PENDING
            node.metadata[GOVERNANCE_PAUSE_NODE_KEY] = True
        elif status is AgentExecutionStatus.FAILED:
            node.status = ExecutionNodeStatus.FAILED
        else:
            node.status = ExecutionNodeStatus.COMPLETED
        return execution, [], status is AgentExecutionStatus.FAILED, False, []

    monkeypatch.setattr(GraphExecutor, "_execute_node", _fake_execute_node)
    return ran


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (AgentExecutionStatus.FAILED, BLOCKED_BY_FAILED_DEPENDENCY),
        (AgentExecutionStatus.NEEDS_INPUT, BLOCKED_BY_PAUSED_DEPENDENCY),
    ],
)
async def test_blocked_branch_waits_and_the_independent_branch_finishes(
    monkeypatch: pytest.MonkeyPatch,
    status: AgentExecutionStatus,
    reason: str,
) -> None:
    ran = _stub_nodes(monkeypatch, {"a": status})
    graph = _graph(_node("a"), _node("x"), _node("b", "a"), _node("c", "b"), _node("y", "x"))

    executions, _, graph, cancelled = await _run(graph, _task())

    assert not cancelled
    assert ran == ["a", "x", "y"]
    assert [result.summary for result in executions if result.summary == "a"] == ["a"]
    for node_id in ("b", "c"):
        node = graph.node_by_id(node_id)
        assert node.status is ExecutionNodeStatus.PENDING
        assert node.execution_result is None
        assert node.metadata[NODE_BLOCKED_METADATA_KEY] == {"reason": reason, "blocking_node_id": "a"}
    if status is AgentExecutionStatus.NEEDS_INPUT:
        assert executions[-1].status is AgentExecutionStatus.NEEDS_INPUT


@pytest.mark.asyncio
async def test_fan_in_waits_for_every_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = _stub_nodes(monkeypatch, {"a": AgentExecutionStatus.FAILED})
    graph = _graph(_node("a"), _node("x"), _node("join", "x", "a"))

    executions, _, graph, _ = await _run(graph, _task())

    assert ran == ["a", "x"]
    assert sorted(result.summary for result in executions) == ["a", "x"]
    assert graph.node_by_id("join").metadata[NODE_BLOCKED_METADATA_KEY]["blocking_node_id"] == "a"


@pytest.mark.asyncio
async def test_ready_nodes_beyond_the_limit_run_later_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = _stub_nodes(monkeypatch)
    graph = _graph(_node("a"), _node("b"), _node("c"))

    executions, _, _, _ = await _run(graph, _task(), max_parallel_nodes=1)

    assert ran == ["a", "b", "c"]
    assert [result.summary for result in executions] == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_siblings_settle_before_an_error_leaves_the_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    finished: list[str] = []

    async def _fake_execute_node(self, graph, task, node, prior_outputs, **kwargs):  # type: ignore[no-untyped-def]
        if node.node_id == "a":
            raise RuntimeError("sibling failed")
        await asyncio.sleep(0.01)
        finished.append(node.node_id)
        node.status = ExecutionNodeStatus.COMPLETED
        return (
            AgentExecutionResult(agent_id="echo", run_id="run", status=AgentExecutionStatus.COMPLETED),
            [],
            False,
            False,
            [],
        )

    monkeypatch.setattr(GraphExecutor, "_execute_node", _fake_execute_node)

    with pytest.raises(RuntimeError, match="sibling failed"):
        await _run(_graph(_node("a"), _node("b")), _task())

    assert finished == ["b"]


@pytest.mark.asyncio
async def test_task_cancellation_still_stops_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[str] = []

    async def _fake_execute_node(self, graph, task, node, prior_outputs, **kwargs):  # type: ignore[no-untyped-def]
        ran.append(node.node_id)
        CancellationCoordinator.request(task)
        node.status = ExecutionNodeStatus.COMPLETED
        result = AgentExecutionResult(agent_id="echo", run_id="run", status=AgentExecutionStatus.COMPLETED)
        node.execution_result = result
        return result, [], False, False, []

    monkeypatch.setattr(GraphExecutor, "_execute_node", _fake_execute_node)

    _, _, graph, cancelled = await _run(_graph(_node("a"), _node("b", "a")), _task())

    assert cancelled
    assert ran == ["a"]
    assert graph.node_by_id("b").status is ExecutionNodeStatus.SKIPPED


def test_replacing_the_failed_dependency_clears_the_block() -> None:
    graph = _graph(_node("a"), _node("b", "a"))
    graph.node_by_id("a").status = ExecutionNodeStatus.FAILED
    assert graph.mark_blocked(graph.node_by_id("b"))

    graph.node_by_id("a").status = ExecutionNodeStatus.COMPLETED

    assert not graph.mark_blocked(graph.node_by_id("b"))
    assert NODE_BLOCKED_METADATA_KEY not in graph.node_by_id("b").metadata
