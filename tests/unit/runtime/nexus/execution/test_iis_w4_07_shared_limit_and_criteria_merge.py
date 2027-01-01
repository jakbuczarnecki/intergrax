# © Artur Czarnecki. All rights reserved.

"""IIS-W4-07 A, P1: parallel branches share one run limit and their results merge by criteria."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from intergrax.contracts.accepted_goal import AcceptedGoal, GoalCriterionId, GoalSuccessCriterion, mint_accepted_goal_id
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.decision_record import CandidateDecision
from intergrax.contracts.decision_verification import (
    validate_verification_finding_code,
    validate_verification_requirement_code,
)
from intergrax.contracts.decision_verification_stage import (
    VerificationStageExecutionClass,
    VerificationStageRegistration,
    verification_stage_registry,
)
from intergrax.contracts.delegation import DelegationSpec
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.domain_verification import (
    DomainVerificationOutcome,
    DomainVerifierId,
    domain_verification_failed,
    domain_verification_passed,
)
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    require_active_execution_id,
    require_active_execution_identity,
)
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.decision_verification import VerificationPipeline
from intergrax.runtime.decision_verification_stages.domain import (
    DOMAIN_VERIFICATION_STAGE_KIND,
    IndependentDomainVerificationStage,
)
from intergrax.runtime.decision_verification_stages.structural import (
    NonEmptyTextStructuralValidator,
    StructuralVerificationStage,
)
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.consumption import consume_llm_call
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.execution.request import ExecutionRequest
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.nexus.execution.execution_graph import (
    BLOCKED_BY_FAILED_DEPENDENCY,
    NODE_BLOCKED_METADATA_KEY,
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_builder import plan_to_execution_graph
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.orchestration import graph_runner
from intergrax.runtime.nexus.orchestration.goal_completion import CriterionStatus, project_goal_completion
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_state import TaskState

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]

_TENANT = "t1"


def _model(
    monkeypatch: pytest.MonkeyPatch,
    totals: dict[str, int] | None = None,
) -> list[str]:
    """Only the model is a fake: it spends one call and takes a while, so branches overlap."""
    ran: list[str] = []

    async def _execute(
        self: StrategyExecutionRouter,
        request: ExecutionRequest[RuntimeRequest, AgentExecutionResult],
    ) -> SimpleNamespace:
        node_id = str(request.input.metadata["graph_node_id"])
        ran.append(node_id)
        consume_llm_call()
        await asyncio.sleep(0.02)
        return SimpleNamespace(
            output=AgentExecutionResult(
                agent_id=request.input.agent_id,
                run_id=require_active_execution_identity()[0],
                status=AgentExecutionStatus.COMPLETED,
                summary=f"output of {node_id}",
                structured_data={"total": (totals or {}).get(node_id, 42)},
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    return ran


async def _in_run(budget: RunBudget | None, work: Callable[[GraphExecutor], Awaitable[None]]):
    registry = AgentRegistry()
    registry.register(EchoAgent())
    executor = GraphExecutor(registry)
    ledger = create_execution_budget_ledger(budget)

    class _Delegate:
        async def execute(self, request: None) -> None:
            del request
            token = None
            if peek_active_execution_budget() is None:
                token = bind_root_execution_budget(execution_id=require_active_execution_id(), ledger=ledger)
            try:
                await work(executor)
            finally:
                if token is not None:
                    reset_active_execution_budget(token)

    await ExecutionBoundary(
        _Delegate(),
        identity=ExecutionIdentityBinding(
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
        authority=ParentExecutionAuthority.unknown(),
    ).execute(None)
    return ledger


@pytest.mark.parametrize(("limit", "admitted"), [(4, 2), (6, 3)])
@pytest.mark.asyncio
async def test_parallel_branches_cannot_reserve_more_than_the_run_limit(
    monkeypatch: pytest.MonkeyPatch, limit: int, admitted: int
) -> None:
    ran = _model(monkeypatch)
    nodes = [
        ExecutionNode(
            node_id=node_id,
            agent_id="echo",
            capability="echo.basic",
            delegation=DelegationSpec(child_agent_id="echo", max_llm_calls=2),
        )
        for node_id in ("x", "y", "z")
    ]
    nodes += [
        ExecutionNode(node_id=f"after-{node_id}", agent_id="echo", capability="echo.basic", depends_on=[node_id])
        for node_id in ("x", "y", "z")
    ]
    task = Task(tenant_id=_TENANT, user_id="u1", message="fan out", context=TaskContext(capability="echo.basic"))
    graph = ExecutionGraph(graph_id="g1", task_id=task.task_id, nodes=nodes)

    async def _work(executor: GraphExecutor) -> None:
        await executor.execute(graph, task)

    ledger = await _in_run(RunBudget(max_llm_calls=limit), _work)

    branches = [graph.node_by_id(node_id) for node_id in ("x", "y", "z")]
    completed = [node for node in branches if node.status is ExecutionNodeStatus.COMPLETED]
    refused = [node for node in branches if node.status is ExecutionNodeStatus.FAILED]
    assert (len(completed), len(refused)) == (admitted, 3 - admitted)
    assert not {node.node_id for node in refused} & set(ran)
    for node in refused:
        dependent = graph.node_by_id(f"after-{node.node_id}")
        assert dependent.metadata[NODE_BLOCKED_METADATA_KEY]["reason"] == BLOCKED_BY_FAILED_DEPENDENCY
    # Independent branches and their dependents finished, inside the one limit.
    assert len(ran) == 2 * admitted
    assert ledger.snapshot_root_available().max_llm_calls == limit - len(ran)


@dataclass(frozen=True, slots=True)
class _Oracle:
    verifier_id: DomainVerifierId = DomainVerifierId("totals-oracle")

    def is_available(self) -> bool:
        return True

    def verify(self, candidate: CandidateDecision[AgentExecutionResult]) -> DomainVerificationOutcome:
        if candidate.artifact.content.structured_data.get("total") == 42:
            return domain_verification_passed()
        return domain_verification_failed(
            requirement_code=validate_verification_requirement_code("totals"),
            finding_code=validate_verification_finding_code("totals.mismatch"),
            message="totals differ",
        )


@dataclass(frozen=True, slots=True)
class _Summary:
    def extract(self, content: AgentExecutionResult) -> str:
        return content.summary or ""


class _Verifiers:
    def resolve(self, verification_ref: str) -> VerificationPipeline[AgentExecutionResult]:
        structural = StructuralVerificationStage(
            validators=(NonEmptyTextStructuralValidator(extractor=_Summary(), field_label="summary"),)
        )
        domain = IndependentDomainVerificationStage(
            verifier=_Oracle(), execution_class=VerificationStageExecutionClass.DETERMINISTIC
        )
        return VerificationPipeline(
            registry=verification_stage_registry(
                tuple(
                    VerificationStageRegistration(kind=stage.kind, stage=stage, required=True)
                    for stage in (structural, domain)
                )
            )
        )


def _criterion(criterion_id: str) -> GoalSuccessCriterion:
    return GoalSuccessCriterion(
        criterion_id=GoalCriterionId(criterion_id),
        statement=f"{criterion_id} totals match",
        mandatory=True,
        verification_stage_kind=DOMAIN_VERIFICATION_STAGE_KIND,
        verification_ref="check:totals",
        evidence_expectation="ledger totals",
    )


@pytest.mark.parametrize(("right_total", "right_satisfied"), [(42, True), (41, False)])
@pytest.mark.asyncio
async def test_parallel_results_merge_under_the_criterion_each_branch_covers(
    monkeypatch: pytest.MonkeyPatch, right_total: int, right_satisfied: bool
) -> None:
    ran = _model(monkeypatch, {"right": right_total})
    goal = AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id=_TENANT,
        revision=1,
        parent=None,
        objective="reconcile",
        success_criteria=(_criterion("left-totals"), _criterion("right-totals")),
        constraints=(),
        scope_refs=(),
        input_refs=(),
        budget_ref="budget:1",
        policy_refs=(),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id="u1",
        accepted_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    task = Task(tenant_id=_TENANT, user_id="u1", message="reconcile", context=TaskContext(capability="echo.basic"))
    plan = NexusPlan(
        plan_id="plan1",
        task_id=task.task_id,
        classification="multi_agent",
        steps=[
            PlanStep(step_id=side, agent_id="echo", capability="echo.basic", covers_criteria=[f"{side}-totals"])
            for side in ("left", "right")
        ],
    )
    graph = plan_to_execution_graph(plan)
    binding = graph_runner.GoalRunBinding(goal, goal.revision_ref, _Verifiers(), lambda: goal.revision_ref)
    statuses: dict[str, CriterionStatus] = {}

    async def _work(executor: GraphExecutor) -> None:
        await executor.execute(graph, task)
        request = await graph_runner._verify_goal(task, binding, plan, graph)  # noqa: SLF001
        execution = graph_runner._active_decision_lineage(task)  # noqa: SLF001
        projection = project_goal_completion(
            goal=goal,
            goal_ref=goal.revision_ref,
            tenant_id=_TENANT,
            execution=execution,
            execution_state=TaskState.VALIDATING,
            evidence=request.evidence.read(goal_ref=goal.revision_ref, execution=execution),
        )
        statuses.update({str(item.criterion_id): item.status for item in projection.criteria})

    await _in_run(None, _work)

    assert sorted(ran) == ["left", "right"]
    assert statuses["left-totals"] is CriterionStatus.SATISFIED
    assert (statuses["right-totals"] is CriterionStatus.SATISFIED) is right_satisfied
