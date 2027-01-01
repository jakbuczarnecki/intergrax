# © Artur Czarnecki. All rights reserved.

"""IIS-W3-06 P1, N1: a live run that only replans is bounded; one that finds things keeps going."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType, PlanDelta
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    require_active_execution_id,
)
from intergrax.contracts.progress_verdict import NonProgressKind, ProgressAction
from intergrax.contracts.run_budget import RunBudget
from intergrax.contracts.structured_json_value import StructuredJsonValue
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
from intergrax.runtime.interrupts.handler import ExecutionInterruptHandler
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph, ExecutionNode, ExecutionNodeStatus
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.orchestration.non_progress import PROGRESS_VERDICT_METADATA_KEY
from intergrax.runtime.nexus.planning.plan_revision import (
    PLAN_REVISION_CONTEXT_METADATA_KEY,
    PlanRevisionContext,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.nexus.retry.retry_engine import RetryRecord
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]

# The fake model would go on far longer than any bound under test.
_MODEL_REQUESTS = 12
_REPLANS = 10


def _step(index: int) -> PlanStep:
    return PlanStep(
        step_id=f"s{index}",
        agent_id="echo",
        capability="echo.basic",
        description=f"look again {index}",
        depends_on=[f"s{index - 1}"] if index else [],
    )


async def _run_live(monkeypatch: pytest.MonkeyPatch, *, productive: bool):
    """Every step asks for one more step; only the model behind the strategy router is a fake."""
    ran: list[str] = []
    task = Task(tenant_id="t1", user_id="u1", message="search", context=TaskContext(capability="echo.basic"))
    plan = NexusPlan(plan_id="plan1", task_id=task.task_id, classification="single_agent", steps=[_step(0)])
    task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY] = PlanRevisionContext(plan=plan).to_metadata()

    async def _execute(
        self: StrategyExecutionRouter,
        request: ExecutionRequest[RuntimeRequest, AgentExecutionResult],
    ) -> SimpleNamespace:
        node_id = str(request.input.metadata["graph_node_id"])
        index = len(ran)
        ran.append(node_id)
        decision: AgentDecision | None = None
        data: dict[str, StructuredJsonValue] = {"answer": node_id}
        if index < _MODEL_REQUESTS:
            accepted = PlanRevisionContext.from_metadata(task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY])
            assert accepted is not None
            decision = AgentDecision(
                type=AgentDecisionType.MODIFY_PLAN,
                reason="look again",
                suggested_plan_delta=PlanDelta(
                    description="look again",
                    parent_plan_id="plan1",
                    parent_revision=accepted.plan.revision,
                    add_nodes=[_step(index + 1).model_dump(mode="json")],
                ),
            )
            data["governance"] = (
                ExecutionInterruptHandler(allow_dynamic_replan=True)
                .resolve_decision(
                    decision,
                    task_id=task.task_id,
                    run_id="run1",
                    agent_id="echo",
                    context={"nexus_replan_boundary": True},
                )
                .model_dump()
            )
        return SimpleNamespace(
            output=AgentExecutionResult(
                agent_id=request.input.agent_id,
                run_id=str(mint_run_id()),
                status=AgentExecutionStatus.COMPLETED,
                summary=f"output of {node_id}",
                evidence=[{"ref": node_id}] if productive else [],
                agent_decision=decision,
                structured_data=data,
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    registry = AgentRegistry()
    registry.register(EchoAgent())
    executor = GraphExecutor(registry)
    graph = ExecutionGraph(
        graph_id="plan1",
        task_id=task.task_id,
        nodes=[ExecutionNode(node_id="s0", agent_id="echo", capability="echo.basic")],
    )
    ledger = create_execution_budget_ledger(RunBudget(max_replans=_REPLANS))

    class _GraphDelegate:
        async def execute(
            self, request: None
        ) -> tuple[list[AgentExecutionResult], list[RetryRecord], ExecutionGraph, bool]:
            del request
            token = None
            if peek_active_execution_budget() is None:
                token = bind_root_execution_budget(execution_id=require_active_execution_id(), ledger=ledger)
            try:
                return await executor.execute(graph, task)
            finally:
                if token is not None:
                    reset_active_execution_budget(token)

    executions = (
        await ExecutionBoundary(
            _GraphDelegate(),
            identity=ExecutionIdentityBinding(
                run_id=mint_run_id(),
                attempt_id=mint_attempt_id(),
                execution_id=mint_execution_id(),
            ),
            authority=ParentExecutionAuthority.unknown(),
        ).execute(None)
    )[0]
    remaining = ledger.snapshot_root_available().max_replans
    assert remaining is not None
    return ran, executions, graph, task, _REPLANS - remaining


@pytest.mark.asyncio
async def test_endless_replanning_gets_one_charged_alternative_then_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    ran, executions, graph, task, replans_charged = await _run_live(monkeypatch, productive=False)

    assert len(ran) < _MODEL_REQUESTS
    verdict = task.metadata[PROGRESS_VERDICT_METADATA_KEY]
    assert verdict["action"] == ProgressAction.STOP.value
    assert verdict["kind"] == NonProgressKind.REVISIONS_WITHOUT_PROGRESS.value
    assert replans_charged == 1
    assert graph.stopped_reason == verdict["reason"]
    assert executions[-1].status is AgentExecutionStatus.FAILED
    assert executions[-1].errors == [verdict["reason"]]


@pytest.mark.asyncio
async def test_replanning_with_new_evidence_runs_to_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    ran, _, graph, task, replans_charged = await _run_live(monkeypatch, productive=True)

    assert ran == [f"s{index}" for index in range(_MODEL_REQUESTS + 1)]
    assert task.metadata[PROGRESS_VERDICT_METADATA_KEY]["action"] == ProgressAction.CONTINUE.value
    assert replans_charged == 0
    assert graph.stopped_reason is None
    assert {node.status for node in graph.nodes} == {ExecutionNodeStatus.COMPLETED}
