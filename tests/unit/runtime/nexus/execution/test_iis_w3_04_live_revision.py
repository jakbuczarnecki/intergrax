# © Artur Czarnecki. All rights reserved.

"""IIS-W3-04 P1, N1: a revision on a live run re-admits changed work and leaves no orphan evidence."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType, PlanDelta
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
from intergrax.contracts.structured_json_value import StructuredJsonValue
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
from intergrax.runtime.interrupts.handler import ExecutionInterruptHandler
from intergrax.runtime.nexus.context.shared_task_context import load_shared_task_context
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph, ExecutionNode
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.planning.plan_revision import (
    PLAN_REVISION_CONTEXT_METADATA_KEY,
    PlanRevisionContext,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep, PlanStepEstimate
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]

_NODE_CALLS = 2


def _delegation() -> DelegationSpec:
    return DelegationSpec(child_agent_id="echo", max_llm_calls=_NODE_CALLS)


def _step(step_id: str, *, description: str = "") -> PlanStep:
    return PlanStep(
        step_id=step_id,
        agent_id="echo",
        capability="echo.basic",
        description=description,
        delegation=_delegation(),
    )


def _node(node_id: str) -> ExecutionNode:
    return ExecutionNode(node_id=node_id, agent_id="echo", capability="echo.basic", delegation=_delegation())


def _governance(delta: PlanDelta) -> tuple[AgentDecision, dict[str, StructuredJsonValue]]:
    """The admitted MODIFY_PLAN decision, resolved by the real interrupt handler."""
    decision = AgentDecision(type=AgentDecisionType.MODIFY_PLAN, reason="new fact", suggested_plan_delta=delta)
    resolution = ExecutionInterruptHandler(allow_dynamic_replan=True).resolve_decision(
        decision,
        task_id="task1",
        run_id="run1",
        agent_id="echo",
        context={"nexus_replan_boundary": True},
    )
    return decision, resolution.model_dump()


async def _run_live(
    monkeypatch: pytest.MonkeyPatch,
    delta: PlanDelta,
    *,
    root_calls: int,
):
    """Real graph executor and ledger; only the model behind the strategy router is a fake."""
    ran: list[str] = []
    held: list[tuple[str, int | None]] = []
    ledger = create_execution_budget_ledger(RunBudget(max_llm_calls=root_calls))
    attempt_id = mint_attempt_id()

    async def _execute(
        self: StrategyExecutionRouter,
        request: ExecutionRequest[RuntimeRequest, AgentExecutionResult],
    ) -> SimpleNamespace:
        node_id = str(request.input.metadata["graph_node_id"])
        ran.append(node_id)
        consume_llm_call()
        held.append((node_id, ledger.snapshot_reservation_remaining(require_active_execution_id()).max_llm_calls))
        decision, resolution = (None, None)
        if node_id == "a" and ran.count("a") == 1:
            decision, resolution = _governance(delta)
        data: dict[str, StructuredJsonValue] = {"answer": node_id}
        if resolution is not None:
            data["governance"] = resolution
        return SimpleNamespace(
            output=AgentExecutionResult(
                agent_id=request.input.agent_id,
                run_id=str(mint_run_id()),
                status=AgentExecutionStatus.COMPLETED,
                summary=f"output of {node_id}",
                agent_decision=decision,
                structured_data=data,
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    registry = AgentRegistry()
    registry.register(EchoAgent())
    executor = GraphExecutor(registry)
    graph = ExecutionGraph(graph_id="plan1", task_id="task1", nodes=[_node("a"), _node("b")])
    task = Task(tenant_id="t1", user_id="u1", message="revise", context=TaskContext(capability="echo.basic"))
    graph.task_id = task.task_id
    plan = NexusPlan(
        plan_id="plan1",
        task_id=task.task_id,
        classification="single_agent",
        steps=[_step("a"), _step("b")],
    )
    task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY] = PlanRevisionContext(plan=plan).to_metadata()

    class _GraphDelegate:
        async def execute(self, request: None) -> None:
            del request
            token = None
            if peek_active_execution_budget() is None:
                token = bind_root_execution_budget(execution_id=require_active_execution_id(), ledger=ledger)
            try:
                await executor.execute(graph, task)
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
    reserved = [
        record
        for record in ledger.export_snapshot(attempt_id).records
        if record.mode is ExecutionBudgetAllocationMode.RESERVED
    ]
    return ran, held, reserved, ledger, graph, task


def _delta(
    *,
    add: list[PlanStep] | None = None,
    replace: list[PlanStep] | None = None,
    remove: list[str] | None = None,
) -> PlanDelta:
    return PlanDelta(
        description="new fact",
        parent_plan_id="plan1",
        parent_revision=0,
        add_nodes=[step.model_dump(mode="json") for step in add or []],
        replace_nodes=[step.model_dump(mode="json") for step in replace or []],
        remove_node_ids=remove or [],
    )


@pytest.mark.asyncio
async def test_changed_node_is_admitted_again_under_the_run_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    delta = _delta(replace=[_step("b", description="revised")])

    ran, held, reserved, ledger, graph, _ = await _run_live(monkeypatch, delta, root_calls=10)

    assert graph.plan_revision == 1
    assert sorted(ran) == ["a", "b", "b"]
    # Each execution, the repeated one included, held its own reservation and released it.
    assert [remaining for _, remaining in held] == [_NODE_CALLS - 1] * 3
    assert len(reserved) == 3
    assert all(record.released for record in reserved)
    # The work done before the revision stays charged.
    assert ledger.snapshot_root_available().max_llm_calls == 10 - 3


@pytest.mark.parametrize(("estimate", "applied"), [(3, True), (4, False)])
@pytest.mark.asyncio
async def test_revision_is_admitted_against_the_remaining_run_budget(
    monkeypatch: pytest.MonkeyPatch, estimate: int, applied: bool
) -> None:
    # Five calls; a and b spend one each before the revision is applied.
    # A new step cannot carry a delegation: the only difference between the cases is the estimate.
    added = _step("e").model_copy(update={"estimate": PlanStepEstimate(llm_calls=estimate), "delegation": None})

    ran, _, _, _, graph, _ = await _run_live(monkeypatch, _delta(add=[added]), root_calls=5)

    assert graph.plan_revision == int(applied)
    assert ("e" in ran) is applied
    assert ("e" in {node.node_id for node in graph.nodes}) is applied


@pytest.mark.asyncio
async def test_removed_node_leaves_no_shared_context_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    ran, _, _, _, graph, task = await _run_live(monkeypatch, _delta(remove=["b"]), root_calls=10)

    assert graph.plan_revision == 1
    assert sorted(ran) == ["a", "b"]
    shared = load_shared_task_context(task)
    assert shared is not None
    assert set(shared.structured_outputs) == {"a"}
    assert shared.withdrawn_node_ids() == {"b"}
    assert "output of b" not in str(shared.withdrawal_tombstones())
    # History stays on the graph, not in what agents read.
    assert [item.node_id for item in graph.superseded_results] == ["b"]
