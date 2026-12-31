# © Artur Czarnecki. All rights reserved.

"""IIS-W4-07: a blocked branch stops only its dependents; independent work continues."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.delegation import DelegationSpec
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    require_active_execution_id,
)
from intergrax.contracts.orchestration_topology import (
    OrchestrationSlotFailure,
    OrchestrationSlotId,
    OrchestrationSlotOutcome,
    OrchestrationSlotStatus,
)
from intergrax.contracts.progress_verdict import PlanningOverhead, ProgressAction, ProgressVerdict
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.execution.budget.models import ExecutionBudgetReservationError
from intergrax.runtime.nexus.context.context_distribution import (
    ContextDistributionRefusal,
    ContextDistributionRefused,
)
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.execution import graph_executor as graph_executor_module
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
from intergrax.runtime.nexus.orchestration.non_progress import (
    PROGRESS_VERDICT_METADATA_KEY,
    history_from_plan,
)
from intergrax.runtime.nexus.planning.plan_revision import (
    PLAN_REVISION_CONTEXT_METADATA_KEY,
    PlanRevisionContext,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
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


async def _passes(graph: ExecutionGraph, task: Task, passes: int = 2) -> list[AgentExecutionResult]:
    """Run ``graph`` as NexusGraphRunner does on a run retry: reset failed nodes and call again."""
    registry = AgentRegistry()
    registry.register(EchoAgent())
    executor = GraphExecutor(registry)

    class _Delegate:
        async def execute(self, _request: object) -> list[AgentExecutionResult]:
            token = bind_root_execution_budget(
                execution_id=require_active_execution_id(),
                ledger=create_execution_budget_ledger(None),
            )
            try:
                executions: list[AgentExecutionResult] = []
                for _ in range(passes):
                    executions = (await executor.execute(graph, task))[0]
                    for node in graph.nodes:
                        if node.status is ExecutionNodeStatus.FAILED:
                            node.status = ExecutionNodeStatus.PENDING
                            node.execution_result = None
                return executions
            finally:
                reset_active_execution_budget(token)

    return await _in_boundary(_Delegate())


async def _in_boundary(delegate: object):  # type: ignore[no-untyped-def]
    return await ExecutionBoundary(
        delegate,
        identity=ExecutionIdentityBinding(
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
        authority=ParentExecutionAuthority.unknown(),
    ).execute(None)


@pytest.mark.asyncio
async def test_retry_runs_only_the_failed_node_again(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = _stub_nodes(monkeypatch, {"b": AgentExecutionStatus.FAILED})
    graph = _graph(_node("a"), _node("b"), _node("c", "a"))

    executions = await _passes(graph, _task())

    assert ran == ["a", "b", "c", "b"]
    assert sorted(result.summary for result in executions) == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_retry_does_not_repeat_a_completed_node_on_the_real_path(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[str] = []
    original = GraphExecutor._execute_node

    async def _counting(self, graph, task, node, prior_outputs, **kwargs):  # type: ignore[no-untyped-def]
        ran.append(node.node_id)
        return await original(self, graph, task, node, prior_outputs, **kwargs)

    monkeypatch.setattr(GraphExecutor, "_execute_node", _counting)
    task = _task()
    graph = _graph(_node("a"), _node("x"))
    graph.task_id = task.task_id

    executions = await _passes(graph, task)

    assert ran == ["a", "x"]
    assert len(executions) == 2


@pytest.mark.asyncio
async def test_retry_for_another_failure_does_not_rerun_a_paused_node(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = _stub_nodes(monkeypatch, {"a": AgentExecutionStatus.FAILED, "p": AgentExecutionStatus.NEEDS_INPUT})
    graph = _graph(_node("a"), _node("p"))

    executions = await _passes(graph, _task())

    assert ran == ["a", "p", "a"]
    assert executions[-1].status is AgentExecutionStatus.NEEDS_INPUT


@pytest.mark.asyncio
async def test_resume_runs_the_paused_node(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = _stub_nodes(monkeypatch, {"p": AgentExecutionStatus.NEEDS_INPUT})
    graph = _graph(_node("p"))
    await _passes(graph, _task(), passes=1)
    restored = ExecutionGraph.model_validate(graph.model_dump(mode="json"))

    await _passes(restored, _task(), passes=1)

    assert ran == ["p", "p"]


@pytest.mark.asyncio
async def test_topology_slot_with_a_failed_dependency_does_not_start(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[str] = []

    async def _fake_work_node(self, graph, task, node, **kwargs):  # type: ignore[no-untyped-def]
        ran.append(node.node_id)
        failed = node.node_id == "a"
        node.status = ExecutionNodeStatus.FAILED if failed else ExecutionNodeStatus.COMPLETED
        return OrchestrationSlotOutcome(
            slot_id=node.orchestration_slot_id,
            status=OrchestrationSlotStatus.FAILURE if failed else OrchestrationSlotStatus.SUCCESS,
            failure=OrchestrationSlotFailure(code="boom", message="boom") if failed else None,
        )

    monkeypatch.setattr(GraphExecutor, "_execute_orchestration_work_node", _fake_work_node)
    graph = _graph(_node("a"), _node("x"), _node("b", "a"), _node("c", "b"), _node("y", "x"))
    for node in graph.nodes:
        node.orchestration_slot_id = OrchestrationSlotId(node.node_id)

    outcomes = await GraphExecutor(AgentRegistry())._execute_orchestration_work_graph(  # noqa: SLF001
        graph,
        _task(),
        node_execution=None,  # type: ignore[arg-type]
        effective_max_concurrency=None,
    )

    assert sorted(ran) == ["a", "x", "y"]
    for node_id in ("b", "c"):
        outcome = outcomes[OrchestrationSlotId(node_id)]
        assert outcome.status is OrchestrationSlotStatus.SKIPPED
        assert outcome.failure is not None
        assert outcome.failure.code == BLOCKED_BY_FAILED_DEPENDENCY
        assert outcome.failure.message.endswith("a")


@pytest.mark.asyncio
async def test_paused_handoff_node_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_nodes(monkeypatch, {"handoff_h1": AgentExecutionStatus.NEEDS_INPUT})
    registry = AgentRegistry()
    registry.register(EchoAgent())
    executor = GraphExecutor(registry)
    graph = _graph(_node("a"))
    execution = AgentExecutionResult(
        agent_id="echo",
        run_id="run",
        status=AgentExecutionStatus.COMPLETED,
        structured_data={"pending_handoff": {"handoff_id": "h1", "from_agent_id": "echo", "to_agent_id": "echo"}},
    )

    class _Delegate:
        async def execute(self, _request: object) -> list[tuple[str, AgentExecutionResult]]:
            return await executor._maybe_execute_handoff(  # noqa: SLF001
                graph,
                _task(),
                graph.node_by_id("a"),
                execution,
                {},
                runtime_ckpt=None,
                plan_criteria=None,
                on_retry=None,
                on_node_start=None,
                on_node_complete=None,
                root_execution_authority=ParentExecutionAuthority.unknown(),
            )

    extras = await _in_boundary(_Delegate())

    assert [(node_id, result.status) for node_id, result in extras] == [
        ("handoff_h1", AgentExecutionStatus.NEEDS_INPUT)
    ]
    assert "handoff_failed" not in graph.node_by_id("a").metadata


@pytest.mark.asyncio
async def test_context_refusal_fails_the_node_and_blocks_only_dependents(monkeypatch: pytest.MonkeyPatch) -> None:
    original = ContextManager.build_agent_context_async

    async def _refusing(self, task, node, prior_outputs, **kwargs):  # type: ignore[no-untyped-def]
        if node.node_id == "a":
            raise ContextDistributionRefused(ContextDistributionRefusal.UNKNOWN_CRITERION)
        return await original(self, task, node, prior_outputs, **kwargs)

    monkeypatch.setattr(ContextManager, "build_agent_context_async", _refusing)
    graph = _graph(_node("a"), _node("x"), _node("b", "a"))

    await _run(graph, _task())

    refused = graph.node_by_id("a")
    assert refused.status is ExecutionNodeStatus.FAILED
    assert refused.metadata["context_distribution_refusal"] == ContextDistributionRefusal.UNKNOWN_CRITERION.value
    assert graph.node_by_id("x").status is ExecutionNodeStatus.COMPLETED
    assert graph.node_by_id("b").metadata[NODE_BLOCKED_METADATA_KEY]["blocking_node_id"] == "a"


def _accepted_plan_task(revision: int) -> Task:
    task = _task()
    plan = NexusPlan(
        plan_id="g1",
        task_id="task1",
        classification="multi",
        revision=revision,
        steps=[PlanStep(step_id="a", agent_id="echo"), PlanStep(step_id="b", agent_id="echo", depends_on=["a"])],
    )
    task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY] = PlanRevisionContext(plan=plan).to_metadata()
    return task


def test_resume_rebuilds_the_graph_of_the_checkpointed_plan_revision() -> None:
    revised = _graph(_node("a"), _node("b", "a"))
    revised.plan_revision = 1
    checkpoint = SimpleNamespace(graph_snapshot=revised.model_dump(mode="json"), plan_revision=1)
    executor = GraphExecutor(AgentRegistry())
    stale = _graph(_node("a"))
    task = _accepted_plan_task(1)

    assert executor._restore_checkpoint_topology(stale, task, checkpoint) is None  # noqa: SLF001

    assert [node.node_id for node in stale.nodes] == ["a", "b"]
    assert stale.plan_revision == 1
    goal, step = executor._context_plan_inputs(task, stale.node_by_id("b"))  # noqa: SLF001
    assert goal is None
    assert step is not None and step.depends_on == ["a"]
    assert executor._restore_checkpoint_topology(_graph(_node("a")), _task(), checkpoint)  # noqa: SLF001


@pytest.mark.asyncio
async def test_plan_revision_hook_runs_before_more_work(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = _stub_nodes(monkeypatch)
    seen: list[list[str]] = []
    changes = iter([True, False])

    async def _revision(self, graph, task, **kwargs):  # type: ignore[no-untyped-def]
        return next(changes, False)

    monkeypatch.setattr(GraphExecutor, "_apply_plan_revisions", _revision)
    executor = GraphExecutor(AgentRegistry())
    graph = _graph(_node("a"), _node("b", "a"))

    async def _hook(revised: ExecutionGraph) -> None:
        seen.append(list(ran))

    class _Delegate:
        async def execute(self, _request: object) -> object:
            return await executor.execute(graph, _task(), on_plan_revised=_hook)

    await _in_boundary(_Delegate())

    assert seen == [["a"]]
    assert ran == ["a", "b"]


@pytest.mark.asyncio
async def test_plan_revision_event_carries_cognition_feedback() -> None:
    published: list[object] = []

    async def _publish(event: object) -> None:
        published.append(event)

    executor = GraphExecutor(AgentRegistry(), event_bus=SimpleNamespace(publish=_publish))
    feedback = {"note": "tool returned nothing"}
    execution = SimpleNamespace(
        agent_id="echo",
        agent_decision=SimpleNamespace(
            type=SimpleNamespace(value="replan"),
            payload={"cognition_feedback.v1": feedback},
        ),
    )
    record = SimpleNamespace(applied=True, refusals=(), model_dump=lambda mode: {})

    class _Delegate:
        async def execute(self, _request: object) -> None:
            await executor._emit_plan_revision_event(_task(), "a", execution, record, 1)  # noqa: SLF001

    await _in_boundary(_Delegate())

    assert published[0].payload["cognition_feedback"] == feedback


@pytest.mark.asyncio
async def test_delegation_requests_the_declared_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    requested: list[object] = []

    async def _refuse(self, **kwargs):  # type: ignore[no-untyped-def]
        requested.append(kwargs["requested_budget"])
        raise ExecutionBudgetReservationError("refused")

    node = _node("a")
    node.delegation = DelegationSpec(child_agent_id="echo", max_cost_micros=5)
    registry = AgentRegistry()
    registry.register(EchoAgent())
    executor = GraphExecutor(registry)
    monkeypatch.setattr(type(executor._child_runner), "execute", _refuse)  # noqa: SLF001

    class _Delegate:
        async def execute(self, _request: object) -> object:
            return await executor.execute(_graph(node), _task())

    await _in_boundary(_Delegate())

    assert requested[0].max_cost_micros == 5


@pytest.mark.asyncio
async def test_delegation_with_a_foreign_parent_run_does_not_start(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node("a")
    node.delegation = DelegationSpec(child_agent_id="echo", parent_run_id="other-run")
    graph = _graph(node)

    await _run(graph, _task())

    assert node.status is ExecutionNodeStatus.FAILED
    assert node.execution_result is not None
    assert node.execution_result.errors[0].startswith("delegation_foreign_parent_run")


def _verdict(action: ProgressAction) -> ProgressVerdict:
    return ProgressVerdict(
        action=action,
        planning=PlanningOverhead(planning_attempts=None, revisions=0, planning_latency_ms=None),
        repeated_element="plan:x",
        reason="non_progress:repeated_plan",
    )


@pytest.mark.asyncio
async def test_alternative_is_charged_once_and_handed_to_pending_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = _stub_nodes(monkeypatch)
    answers = iter([_verdict(ProgressAction.ALTERNATIVE), None])
    charged: list[str] = []
    recorded: list[ProgressVerdict] = []
    monkeypatch.setattr(graph_executor_module, "observe_graph_progress", lambda *a, **k: next(answers))
    monkeypatch.setattr(graph_executor_module, "consume_replan", lambda: charged.append("replan"))
    monkeypatch.setattr(graph_executor_module, "record_alternative", lambda meta, verdict: recorded.append(verdict))
    graph = _graph(_node("a"), _node("b", "a"))

    await _run(graph, _task())

    assert ran == ["a", "b"]
    assert charged == ["replan"]
    assert len(recorded) == 1
    assert graph.node_by_id("b").metadata["replan_feedback"] == ["non_progress:repeated_plan"]


@pytest.mark.asyncio
async def test_slow_but_productive_run_continues(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = _stub_nodes(monkeypatch)
    stubbed = GraphExecutor._execute_node

    async def _with_evidence(self, graph, task, node, prior_outputs, **kwargs):  # type: ignore[no-untyped-def]
        outcome = await stubbed(self, graph, task, node, prior_outputs, **kwargs)
        outcome[0].evidence.append({"found": node.node_id})
        return outcome

    async def _revision(self, graph, task, **kwargs):  # type: ignore[no-untyped-def]
        context = PlanRevisionContext.from_metadata(task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY])
        plan = context.plan.model_copy(update={"revision": context.plan.revision + 1})
        task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY] = replace(context, plan=plan).to_metadata()
        return False

    monkeypatch.setattr(GraphExecutor, "_execute_node", _with_evidence)
    monkeypatch.setattr(GraphExecutor, "_apply_plan_revisions", _revision)
    task = _accepted_plan_task(0)
    graph = _graph(_node("a"), _node("b", "a"), _node("c", "b"), _node("d", "c"))

    await _run(graph, task)

    assert ran == ["a", "b", "c", "d"]
    assert task.metadata[PROGRESS_VERDICT_METADATA_KEY]["action"] == ProgressAction.CONTINUE.value
    context = PlanRevisionContext.from_metadata(task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY])
    assert len(history_from_plan(context.plan)) == 4


@pytest.mark.asyncio
async def test_stop_keeps_completed_results_and_a_retry_runs_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = _stub_nodes(monkeypatch)
    observed: list[str] = []

    def _stop(metadata, graph, **facts):  # type: ignore[no-untyped-def]
        observed.append("batch")
        verdict = _verdict(ProgressAction.STOP)
        metadata[PROGRESS_VERDICT_METADATA_KEY] = verdict.to_metadata()
        return verdict

    monkeypatch.setattr(graph_executor_module, "observe_graph_progress", _stop)
    graph = _graph(_node("a"), _node("b", "a"), _node("c", "b"))

    executions = await _passes(graph, _task())

    assert ran == ["a"]
    assert observed == ["batch"]
    assert graph.node_by_id("a").status is ExecutionNodeStatus.COMPLETED
    assert NODE_BLOCKED_METADATA_KEY in graph.node_by_id("c").metadata
    assert [result.status for result in executions] == [
        AgentExecutionStatus.COMPLETED,
        AgentExecutionStatus.FAILED,
    ]
    assert executions[-1].errors == ["non_progress:repeated_plan"]


def _stop_every_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    def _stop(metadata, graph, **facts):  # type: ignore[no-untyped-def]
        verdict = _verdict(ProgressAction.STOP)
        metadata[PROGRESS_VERDICT_METADATA_KEY] = verdict.to_metadata()
        return verdict

    monkeypatch.setattr(graph_executor_module, "observe_graph_progress", _stop)


@pytest.mark.asyncio
async def test_stop_with_nothing_left_to_start_changes_no_node(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_nodes(monkeypatch)
    _stop_every_batch(monkeypatch)
    graph = _graph(_node("a"))
    task = _task()

    executions = (await _run(graph, task))[0]

    assert graph.node_by_id("a").status is ExecutionNodeStatus.COMPLETED
    assert [result.status for result in executions] == [AgentExecutionStatus.COMPLETED]
    assert task.metadata[PROGRESS_VERDICT_METADATA_KEY]["action"] == ProgressAction.STOP.value
    assert graph.stopped_reason is None


@pytest.mark.asyncio
async def test_stop_leaves_a_paused_graph_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_nodes(monkeypatch, {"b": AgentExecutionStatus.NEEDS_INPUT})
    _stop_every_batch(monkeypatch)
    graph = _graph(_node("a"), _node("b"), _node("c", "b"))

    executions = (await _run(graph, _task()))[0]

    assert graph.node_by_id("b").status is ExecutionNodeStatus.PENDING
    assert graph.node_by_id("c").status is ExecutionNodeStatus.PENDING
    assert executions[-1].status is AgentExecutionStatus.NEEDS_INPUT
    assert graph.stopped_reason is None


@pytest.mark.asyncio
async def test_a_stored_stop_does_not_block_the_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = _stub_nodes(monkeypatch)
    task = _task()
    task.metadata[PROGRESS_VERDICT_METADATA_KEY] = _verdict(ProgressAction.STOP).to_metadata()

    await _run(_graph(_node("a")), task)

    assert ran == ["a"]
    assert PROGRESS_VERDICT_METADATA_KEY not in task.metadata
