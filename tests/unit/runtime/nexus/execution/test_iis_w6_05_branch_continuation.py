# © Artur Czarnecki. All rights reserved.

"""IIS-W6-05: a local obstruction holds only the work that depends on it."""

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
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.nexus.execution.execution_graph import (
    BLOCKED_BY_FAILED_DEPENDENCY,
    BLOCKED_BY_PAUSED_DEPENDENCY,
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
    return ExecutionNode(node_id=node_id, capability="echo.basic", depends_on=list(depends_on))


def _graph(*nodes: ExecutionNode) -> ExecutionGraph:
    return ExecutionGraph(graph_id="g1", task_id="task1", nodes=list(nodes))


def _task() -> Task:
    return Task(tenant_id="t1", user_id="u1", message="branch", context=TaskContext(capability="echo.basic"))


def _stub_nodes(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: dict[str, BaseException | AgentExecutionStatus],
) -> list[str]:
    """Record the nodes that ran; ``outcomes`` names the ones that do not complete."""
    ran: list[str] = []

    async def _execute(self: StrategyExecutionRouter, request: object) -> object:
        runtime_request = request.input  # type: ignore[attr-defined]
        node_id = runtime_request.metadata["graph_node_id"]
        ran.append(node_id)
        outcome = outcomes.get(node_id, AgentExecutionStatus.COMPLETED)
        if isinstance(outcome, BaseException):
            raise outcome
        completed = outcome is AgentExecutionStatus.COMPLETED
        paused = outcome is AgentExecutionStatus.NEEDS_INPUT
        return SimpleNamespace(
            output=AgentExecutionResult(
                agent_id=runtime_request.agent_id,
                run_id=str(mint_run_id()),
                status=outcome,
                summary="done" if completed else "",
                structured_data={"answer": "done"} if completed else {},
                errors=[] if completed or paused else ["boom"],
                human_request=(HumanRequest(request_id="h1", prompt="approve", timeout_seconds=60) if paused else None),
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    return ran


async def _run(graph: ExecutionGraph, task: Task):
    registry = AgentRegistry()
    registry.register(EchoAgent())
    executor = GraphExecutor(registry)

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


def _status(graph: ExecutionGraph) -> dict[str, ExecutionNodeStatus]:
    return {node.node_id: node.status for node in graph.nodes}


@pytest.mark.asyncio
async def test_waiting_branch_keeps_its_reason_and_deadline_while_others_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran = _stub_nodes(monkeypatch, {"a": AgentExecutionStatus.NEEDS_INPUT})
    graph = _graph(_node("a"), _node("b", "a"), _node("c"), _node("d", "c"))

    executions, _, _, _ = await _run(graph, _task())

    assert sorted(ran) == ["a", "c", "d"]
    waiting = graph.node_by_id("a")
    assert waiting.metadata["governance_pause"] is True
    assert waiting.execution_result.human_request.timeout_seconds == 60
    blocked = graph.node_by_id("b").metadata[NODE_BLOCKED_METADATA_KEY]
    assert blocked == {"reason": BLOCKED_BY_PAUSED_DEPENDENCY, "blocking_node_id": "a"}
    assert executions[-1].status is AgentExecutionStatus.NEEDS_INPUT


@pytest.mark.parametrize("error", [TimeoutError("node timed out"), ValueError("unclassified")])
@pytest.mark.asyncio
async def test_only_a_node_local_error_lets_the_other_branch_continue(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    ran = _stub_nodes(monkeypatch, {"a": error})
    graph = _graph(_node("a"), _node("b", "a"), _node("c"), _node("d", "c"))

    with pytest.raises(type(error), match=str(error)):
        await _run(graph, _task())

    local = isinstance(error, TimeoutError)
    assert sorted(ran) == (["a", "c", "d"] if local else ["a", "c"])
    assert graph.node_by_id("b").status is ExecutionNodeStatus.PENDING
    if local:
        assert graph.node_by_id("a").status is ExecutionNodeStatus.FAILED
        assert graph.node_by_id("d").status is ExecutionNodeStatus.COMPLETED
        blocked = graph.node_by_id("b").metadata[NODE_BLOCKED_METADATA_KEY]
        assert blocked == {"reason": BLOCKED_BY_FAILED_DEPENDENCY, "blocking_node_id": "a"}


@pytest.mark.asyncio
async def test_local_error_of_a_single_node_still_leaves_the_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = _stub_nodes(monkeypatch, {"a": TimeoutError("node timed out")})
    graph = _graph(_node("a"), _node("b", "a"))

    with pytest.raises(TimeoutError):
        await _run(graph, _task())

    assert ran == ["a"]
    assert _status(graph) == {"a": ExecutionNodeStatus.FAILED, "b": ExecutionNodeStatus.PENDING}


@pytest.mark.asyncio
async def test_obstructed_branch_does_not_shrink_a_swarm_level(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = _stub_nodes(monkeypatch, {"a": AgentExecutionStatus.FAILED})
    graph = _graph(
        _node("a"),
        _node("b"),
        _node("c"),
        _node("d", "a"),
        _node("e", "b"),
        _node("f", "c"),
    )
    task = _task()
    task.metadata["coordination_pattern"] = "swarm"

    await _run(graph, task)

    assert sorted(set(ran)) == ["a", "b", "c", "e", "f"]
    assert graph.node_by_id("d").status is ExecutionNodeStatus.PENDING
    assert graph.node_by_id("e").status is ExecutionNodeStatus.COMPLETED
