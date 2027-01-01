# © Artur Czarnecki. All rights reserved.

"""IIS-W4-07 N1: a blocked branch leaks no reservation and the merge effect is applied once."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_decision import HumanRequest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.delegation import DelegationSpec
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
from intergrax.runtime.execution.budget.models import ExecutionBudgetAllocationMode
from intergrax.runtime.execution.request import ExecutionRequest
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.nexus.execution.execution_graph import (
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

_ROOT_CALLS = 20
_NODE_CALLS = 2


def _node(node_id: str, *depends_on: str) -> ExecutionNode:
    return ExecutionNode(
        node_id=node_id,
        agent_id="echo",
        capability="echo.basic",
        depends_on=list(depends_on),
        delegation=DelegationSpec(child_agent_id="echo", max_llm_calls=_NODE_CALLS),
    )


@pytest.mark.parametrize("obstacle", [AgentExecutionStatus.FAILED, AgentExecutionStatus.NEEDS_INPUT])
@pytest.mark.asyncio
async def test_blocked_branch_leaves_no_reservation_and_merge_runs_once(
    monkeypatch: pytest.MonkeyPatch,
    obstacle: AgentExecutionStatus,
) -> None:
    ran: list[str] = []
    held: list[int | None] = []
    merge_effects: list[str] = []

    async def _execute(
        self: StrategyExecutionRouter,
        request: ExecutionRequest[RuntimeRequest, AgentExecutionResult],
    ) -> SimpleNamespace:
        runtime_request = request.input
        node_id = str(runtime_request.metadata["graph_node_id"])
        ran.append(node_id)
        consume_llm_call()
        held.append(ledger.snapshot_reservation_remaining(require_active_execution_id()).max_llm_calls)
        status = obstacle if node_id == "a" else AgentExecutionStatus.COMPLETED
        if node_id == "merge":
            merge_effects.append(node_id)
        paused = status is AgentExecutionStatus.NEEDS_INPUT
        failed = status is AgentExecutionStatus.FAILED
        return SimpleNamespace(
            output=AgentExecutionResult(
                agent_id=runtime_request.agent_id,
                run_id=str(mint_run_id()),
                status=status,
                summary="" if failed or paused else "done",
                structured_data={} if failed or paused else {"answer": "done"},
                errors=["boom"] if failed else [],
                human_request=HumanRequest(request_id="h1", prompt="approve") if paused else None,
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    registry = AgentRegistry()
    registry.register(EchoAgent())
    executor = GraphExecutor(registry)
    graph = ExecutionGraph(
        graph_id="g1",
        task_id="task1",
        nodes=[_node("a"), _node("x"), _node("y"), _node("b", "a"), _node("merge", "x", "y")],
    )
    task = Task(tenant_id="t1", user_id="u1", message="merge", context=TaskContext(capability="echo.basic"))
    graph.task_id = task.task_id
    ledger = create_execution_budget_ledger(RunBudget(max_llm_calls=_ROOT_CALLS))
    attempt_id = mint_attempt_id()

    def _assert_nothing_reserved() -> None:
        records = ledger.export_snapshot(attempt_id).records
        reserved = [record for record in records if record.mode is ExecutionBudgetAllocationMode.RESERVED]
        assert reserved
        assert [record for record in reserved if not record.released] == []
        # Only real consumption is missing from the run pool: no hold of a blocked branch remains.
        assert ledger.snapshot_root_available().max_llm_calls == _ROOT_CALLS - len(ran)

    class _GraphDelegate:
        async def execute(self, _request: object) -> None:
            token = None
            if peek_active_execution_budget() is None:
                token = bind_root_execution_budget(execution_id=require_active_execution_id(), ledger=ledger)
            try:
                await executor.execute(graph, task)
                _assert_nothing_reserved()
                # A run retry as the graph runner does it: failed nodes are reset and the graph runs again.
                for node in graph.nodes:
                    if node.status is ExecutionNodeStatus.FAILED:
                        node.status = ExecutionNodeStatus.PENDING
                        node.execution_result = None
                await executor.execute(graph, task)
                _assert_nothing_reserved()
            finally:
                if token is not None:
                    reset_active_execution_budget(token)

    await ExecutionBoundary(
        _GraphDelegate(),
        identity=ExecutionIdentityBinding(
            run_id=mint_run_id(),
            attempt_id=attempt_id,
            execution_id=mint_execution_id(),
        ),
        authority=ParentExecutionAuthority.unknown(),
    ).execute(None)

    assert merge_effects == ["merge"]
    assert "b" not in ran
    assert NODE_BLOCKED_METADATA_KEY in graph.node_by_id("b").metadata
    # Every step that ran held its own reservation while running.
    assert set(held) == {_NODE_CALLS - 1}
