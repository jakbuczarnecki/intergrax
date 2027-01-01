# © Artur Czarnecki. All rights reserved.

"""IIS-W4-06 P1, N1: a takeover never overlaps, honours no stale assignment and keeps finished work."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    require_active_execution_id,
)
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.execution.request import ExecutionRequest
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.nexus.context.shared_task_context import load_shared_task_context
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import ROLE_REPLACEMENT_METADATA_KEY, GraphExecutor
from intergrax.runtime.nexus.retry.retry_engine import RetryEngine, RetryPolicy, RetryRecord
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.contract import build_agent_contract
from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]


class _Agent(EchoAgent):
    def __init__(self, agent_id: str) -> None:
        super().__init__()
        self._contract = build_agent_contract().model_copy(update={"id": agent_id})

    def get_contract(self) -> AgentContract:
        return self._contract


def _node(node_id: str, *depends_on: str) -> ExecutionNode:
    return ExecutionNode(node_id=node_id, agent_id="alpha", capability="echo.basic", depends_on=list(depends_on))


def _task() -> Task:
    return Task(tenant_id="t1", user_id="u1", message="replace", context=TaskContext(capability="echo.basic"))


def _stub_model(monkeypatch: pytest.MonkeyPatch, failing: set[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """Only the model is a fake; it takes a while, so an overlapping execution would show."""
    trace: list[tuple[str, str, str]] = []

    async def _execute(
        self: StrategyExecutionRouter,
        request: ExecutionRequest[RuntimeRequest, AgentExecutionResult],
    ) -> SimpleNamespace:
        node_id = str(request.input.metadata["graph_node_id"])
        agent_id = request.input.agent_id
        trace.append(("start", node_id, agent_id))
        await asyncio.sleep(0.02)
        trace.append(("end", node_id, agent_id))
        failed = (node_id, agent_id) in failing
        return SimpleNamespace(
            output=AgentExecutionResult(
                agent_id=agent_id,
                run_id=str(mint_run_id()),
                status=AgentExecutionStatus.FAILED if failed else AgentExecutionStatus.COMPLETED,
                summary="" if failed else f"output of {node_id}",
                structured_data={} if failed else {"answer": node_id},
                artifacts=[] if failed else [{"name": f"file-{node_id}"}],
                errors=["boom"] if failed else [],
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    return trace


async def _run(graph: ExecutionGraph, task: Task):
    registry = AgentRegistry()
    registry.register(_Agent("alpha"))
    registry.register(_Agent("beta"))
    executor = GraphExecutor(
        registry,
        event_bus=RuntimeEventBus(record_history=True),
        retry_engine=RetryEngine(registry, policy=RetryPolicy(retry_alternate_agent=False)),
    )

    class _GraphDelegate:
        async def execute(
            self, request: None
        ) -> tuple[list[AgentExecutionResult], list[RetryRecord], ExecutionGraph, bool]:
            del request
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


@pytest.mark.asyncio
async def test_substitute_starts_only_after_the_predecessor_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = _stub_model(monkeypatch, {("a", "alpha")})
    graph = ExecutionGraph(graph_id="g1", task_id="task1", nodes=[_node("a")])

    await _run(graph, _task())

    assert trace == [
        ("start", "a", "alpha"),
        ("end", "a", "alpha"),
        ("start", "a", "beta"),
        ("end", "a", "beta"),
    ]
    assert graph.node_by_id("a").status is ExecutionNodeStatus.COMPLETED


@pytest.mark.parametrize(("plan_revision", "agent"), [(0, "beta"), (1, "alpha")])
@pytest.mark.asyncio
async def test_assignment_of_an_older_plan_revision_is_not_applied(
    monkeypatch: pytest.MonkeyPatch, plan_revision: int, agent: str
) -> None:
    trace = _stub_model(monkeypatch, set())
    graph = ExecutionGraph(graph_id="g1", task_id="task1", nodes=[_node("a")], plan_revision=plan_revision)
    task = _task()
    # An exchange recorded while revision 0 was the accepted plan.
    task.metadata[ROLE_REPLACEMENT_METADATA_KEY] = {"a:0": {"replaced": ["alpha"], "current": "beta"}}

    await _run(graph, task)

    assert [entry[2] for entry in trace if entry[0] == "start"] == [agent]


@pytest.mark.asyncio
async def test_takeover_keeps_finished_work_and_its_artifacts(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = _stub_model(monkeypatch, {("b", "alpha")})
    graph = ExecutionGraph(graph_id="g1", task_id="task1", nodes=[_node("a"), _node("b", "a")])
    task = _task()

    executions, _, graph, _ = await _run(graph, task)

    assert [entry[1:] for entry in trace if entry[0] == "start"] == [("a", "alpha"), ("b", "alpha"), ("b", "beta")]
    first = graph.node_by_id("a")
    assert first.status is ExecutionNodeStatus.COMPLETED
    assert first.execution_result is not None
    assert first.execution_result.artifacts == [{"name": "file-a"}]
    shared = load_shared_task_context(task)
    assert shared is not None
    assert shared.structured_outputs["a"]["summary"] == "output of a"
    assert shared.withdrawn_node_ids() == frozenset()
    assert [result.summary for result in executions] == ["output of a", "output of b"]
