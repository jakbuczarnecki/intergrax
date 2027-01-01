# © Artur Czarnecki. All rights reserved.

"""IIS-W6-03 N1: the output a local retry replaces is read by no consumer."""

from __future__ import annotations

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
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.contract import build_agent_contract
from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]

_STALE = "STALE-OUTPUT-7f3a"
_FRESH = "FRESH-OUTPUT-91bc"


class _Agent(EchoAgent):
    def __init__(self, agent_id: str) -> None:
        super().__init__()
        self._contract = build_agent_contract().model_copy(update={"id": agent_id})

    def get_contract(self) -> AgentContract:
        return self._contract


def _output(agent_id: str, marker: str, *, failed: bool) -> AgentExecutionResult:
    return AgentExecutionResult(
        agent_id=agent_id,
        run_id=str(mint_run_id()),
        status=AgentExecutionStatus.FAILED if failed else AgentExecutionStatus.COMPLETED,
        summary=marker,
        structured_data={"answer": marker},
        errors=["boom"] if failed else [],
    )


@pytest.mark.asyncio
async def test_no_consumer_reads_the_output_a_local_retry_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    consumed: list[str] = []

    async def _execute(
        self: StrategyExecutionRouter,
        request: ExecutionRequest[RuntimeRequest, AgentExecutionResult],
    ) -> SimpleNamespace:
        runtime_request = request.input
        agent_id = runtime_request.agent_id
        calls.append(agent_id)
        if agent_id == "producer":
            first = calls.count("producer") == 1
            return SimpleNamespace(output=_output(agent_id, _STALE if first else _FRESH, failed=first))
        consumed.append(f"{runtime_request.message}\n{runtime_request.metadata}")
        return SimpleNamespace(output=_output(agent_id, "consumed", failed=False))

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    registry = AgentRegistry()
    for agent_id in ("producer", "consumer"):
        registry.register(_Agent(agent_id))
    executor = GraphExecutor(registry)
    graph = ExecutionGraph(
        graph_id="g1",
        task_id="task1",
        nodes=[
            ExecutionNode(node_id="a", agent_id="producer", capability="echo.basic"),
            ExecutionNode(node_id="b", agent_id="consumer", capability="echo.basic", depends_on=["a"]),
        ],
    )
    task = Task(tenant_id="t1", user_id="u1", message="correct", context=TaskContext(capability="echo.basic"))
    returned: list[AgentExecutionResult] = []

    class _GraphDelegate:
        async def execute(self, _request: object) -> None:
            token = None
            if peek_active_execution_budget() is None:
                token = bind_root_execution_budget(
                    execution_id=require_active_execution_id(),
                    ledger=create_execution_budget_ledger(None),
                )
            try:
                returned.extend((await executor.execute(graph, task))[0])
            finally:
                if token is not None:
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

    assert calls == ["producer", "producer", "consumer"]
    assert [node.status for node in graph.nodes] == [ExecutionNodeStatus.COMPLETED] * 2
    assert _FRESH in consumed[0]
    assert _STALE not in consumed[0]
    assert graph.node_by_id("a").execution_result.summary == _FRESH
    assert [result.summary for result in returned] == [_FRESH, "consumed"]
    assert _STALE not in graph.model_dump_json()
    assert _STALE not in str(task.metadata)
