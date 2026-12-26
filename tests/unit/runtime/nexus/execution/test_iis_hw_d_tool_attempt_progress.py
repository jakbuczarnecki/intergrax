# © Artur Czarnecki. All rights reserved.

"""IIS-W3-06: recorded calls stop a looping node and never a productive run."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.declarative_tool_invoke_result import DeclarativeToolInvokeResult
from intergrax.contracts.progress_verdict import NonProgressKind, ProgressObservation
from intergrax.knowledge.contracts.validation import JsonObject
from intergrax.runtime.nexus.execution import graph_executor as executor_module
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import (
    TOOL_ATTEMPT_FACTS_NODE_KEY,
    GraphExecutor,
    _record_tool_attempts,
)
from intergrax.runtime.nexus.orchestration.non_progress import (
    PROGRESS_VERDICT_METADATA_KEY,
    plan_signature,
    with_history,
)
from intergrax.runtime.nexus.planning.plan_revision import (
    PLAN_REVISION_CONTEXT_METADATA_KEY,
    PlanRevisionContext,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

pytestmark = pytest.mark.unit


class _Invoker:
    def __init__(self, *outputs: dict[Any, Any]) -> None:
        self._outputs = list(outputs) or [{"v": 1}]

    async def invoke(
        self,
        *,
        tenant_id: str,
        run_id: str,
        task_id: str,
        agent_id: str,
        tool_id: str,
        args: JsonObject,
        idempotency_key: str | None,
    ) -> DeclarativeToolInvokeResult:
        output = self._outputs.pop(0) if len(self._outputs) > 1 else self._outputs[0]
        return DeclarativeToolInvokeResult(status="success", output=output)


async def _calls(node: ExecutionNode, times: int, *outputs: dict[Any, Any]) -> list[DeclarativeToolInvokeResult]:
    invoker = _record_tool_attempts(_Invoker(*outputs), node)
    assert invoker is not None
    return [
        await invoker.invoke(
            tenant_id="t",
            run_id="r",
            task_id="k",
            agent_id="a",
            tool_id="read",
            args={"path": "doc"},
            idempotency_key=None,
        )
        for _ in range(times)
    ]


def _node(node_id: str, status: ExecutionNodeStatus) -> ExecutionNode:
    return ExecutionNode(node_id=node_id, agent_id="a", status=status)


def _plan(task_id: str, plan_id: str = "p3") -> NexusPlan:
    return NexusPlan(
        plan_id=plan_id,
        task_id=task_id,
        classification="",
        steps=[PlanStep(step_id="s1", agent_id="a", description="work")],
    )


def _task(history: tuple[ProgressObservation, ...] = ()) -> Task:
    task = Task(tenant_id="t", user_id="u", message="hi", context=TaskContext())
    plan = with_history(_plan(task.task_id), history)
    task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY] = PlanRevisionContext(plan=plan).to_metadata()
    return task


def _observe(task: Task, *nodes: ExecutionNode) -> Any:
    graph = ExecutionGraph(graph_id="p3", task_id=task.task_id, nodes=list(nodes))
    done = AgentExecutionResult(agent_id="a", run_id="r", status=AgentExecutionStatus.COMPLETED)
    GraphExecutor(AgentRegistry())._observe_progress(graph, task, requests=[done])
    return task.metadata[PROGRESS_VERDICT_METADATA_KEY].get("kind")


@pytest.fixture(autouse=True)
def _free_replan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(executor_module, "consume_replan", lambda: None)


@pytest.mark.asyncio
async def test_parallel_identical_reads_are_not_a_loop() -> None:
    nodes = [_node(f"n{index}", ExecutionNodeStatus.COMPLETED) for index in range(3)]
    for node in nodes:
        await _calls(node, 1)

    assert _observe(_task(), *nodes) is None


@pytest.mark.asyncio
async def test_single_calls_of_different_failed_nodes_do_not_add_up() -> None:
    nodes = [_node(f"n{index}", ExecutionNodeStatus.FAILED) for index in range(3)]
    for node in nodes:
        await _calls(node, 1)

    assert _observe(_task(), *nodes) is None


@pytest.mark.asyncio
async def test_repeated_polling_in_a_completed_node_is_not_a_loop() -> None:
    node = _node("n1", ExecutionNodeStatus.COMPLETED)
    await _calls(node, 3)

    assert _observe(_task(), node) is None
    assert TOOL_ATTEMPT_FACTS_NODE_KEY not in node.metadata


@pytest.mark.asyncio
async def test_paused_node_is_not_charged_for_calls_repeated_after_resume() -> None:
    task = _task()
    node = _node("n1", ExecutionNodeStatus.PENDING)
    await _calls(node, 2)
    _observe(task, node)

    node.status = ExecutionNodeStatus.FAILED
    await _calls(node, 1)

    assert _observe(task, node) is None


@pytest.mark.asyncio
async def test_failed_node_with_identical_retries_is_detected() -> None:
    node = _node("n1", ExecutionNodeStatus.FAILED)
    await _calls(node, 3)

    assert _observe(_task(), node) == NonProgressKind.IDENTICAL_TOOL_RETRY.value


@pytest.mark.asyncio
async def test_plan_repeat_is_detected_despite_varying_tool_output() -> None:
    signature = plan_signature(_plan("any"))
    history = tuple(
        ProgressObservation(plan_id=plan_id, plan_revision=0, plan_signature=signature, admitted=True)
        for plan_id in ("p1", "p2")
    )
    node = _node("n1", ExecutionNodeStatus.FAILED)
    await _calls(node, 1, {"at": "2026-01-01"})

    assert _observe(_task(history), node) == NonProgressKind.REPEATED_PLAN.value


@pytest.mark.asyncio
async def test_undigestible_output_keeps_the_result_and_records_nothing() -> None:
    circular: dict[str, Any] = {}
    circular["self"] = circular
    for output in ({1: "a", "b": 2}, circular):
        node = _node("n1", ExecutionNodeStatus.FAILED)

        (result,) = await _calls(node, 1, output)

        assert result.status == "success"
        assert result.output is output
        assert TOOL_ATTEMPT_FACTS_NODE_KEY not in node.metadata
