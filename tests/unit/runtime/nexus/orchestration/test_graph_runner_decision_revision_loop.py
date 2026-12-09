# © Artur Czarnecki. All rights reserved.

"""Graph-final Decision revision loop: re-run the final node on BLOCK while revisions remain."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_execution_result import (
    AgentExecutionResult,
    AgentExecutionStatus,
)
from intergrax.contracts.decision_flow_gate import DecisionFlowHostAction
from intergrax.contracts.decision_revision import DecisionRevisionDisposition
from intergrax.contracts.execution_identity import mint_attempt_id, mint_run_id
from intergrax.contracts.validation import ValidationResult
from intergrax.runtime import decision_flow_host
from intergrax.runtime.execution.attempt_lifecycle import (
    AttemptLifecycleService,
    InMemoryAttemptLifecycleStore,
)
from intergrax.runtime.execution.execution_terminal import (
    ExecutionTerminalService,
    InMemoryExecutionTerminalStore,
)
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.orchestration.graph_runner import NexusGraphRunner
from intergrax.runtime.nexus.planning.task_planner import NexusPlan
from intergrax.runtime.nexus.response.final_response_composer import FinalResponseComposer
from intergrax.runtime.task.task import TaskState
from intergrax.runtime.task.task_lifecycle import TaskLifecycle
from intergrax.runtime.task.task_trace import TaskTraceEmitter
from testing_support.builder import build_task_for_tests
from testing_support.graph_execution_context import bound_graph_execution_context
from testing_support.runtime_event_metric_scope_for_tests import (
    open_runtime_event_metric_scope_for_tests,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_FEEDBACK = "challenge: claim not supported"


def _execution(summary: str) -> AgentExecutionResult:
    return AgentExecutionResult(
        agent_id="agent_a",
        run_id="run_1",
        status=AgentExecutionStatus.COMPLETED,
        summary=summary,
    )


def _flow_result(*, block: bool, disposition: DecisionRevisionDisposition) -> SimpleNamespace:
    record = SimpleNamespace(challenge=SimpleNamespace(finding=SimpleNamespace(message=_FEEDBACK)))
    return SimpleNamespace(
        host_action=DecisionFlowHostAction.BLOCK if block else DecisionFlowHostAction.CONTINUE,
        revision_decision=SimpleNamespace(disposition=disposition) if block else None,
        verification_result=SimpleNamespace(stage_records=(record,) if block else ()),
        authority_reason="decision_verification_rejected" if block else None,
    )


async def _run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    flow_results: list[SimpleNamespace],
    max_revisions: int,
) -> tuple[TaskState, int, ExecutionNode, list[object]]:
    task = build_task_for_tests(
        seed="graph-final-revision",
        tenant_id="tenant",
        user_id="user",
        message="hello",
    ).model_copy(update={"state": TaskState.RUNNING})
    node = ExecutionNode(
        node_id="n1",
        agent_id="agent_a",
        capability="test.cap",
        status=ExecutionNodeStatus.COMPLETED,
    )
    graph = ExecutionGraph(graph_id="graph_rev", task_id=task.task_id, nodes=[node])
    node.execution_result = _execution("first")

    seen_feedback: list[object] = []

    async def _execute(*_args: object, **_kwargs: object) -> tuple[list[AgentExecutionResult], list, object, bool]:
        seen_feedback.append(node.metadata.get("critic_feedback"))
        revised = _execution(f"pass_{len(seen_feedback)}")
        node.execution_result = revised
        return [revised], [], graph, False

    registry = MagicMock()
    agent = MagicMock()
    agent.get_contract.return_value = AgentContract(
        id="agent_a",
        name="agent_a",
        description="revision loop stub",
        capabilities=["test.cap"],
    )
    registry.get.return_value = agent
    run_id = mint_run_id()
    graph_executor = MagicMock()
    first_batch = ([node.execution_result], [], graph, False)

    calls = {"n": 0}

    async def _execute_dispatch(
        *args: object, **kwargs: object
    ) -> tuple[list[AgentExecutionResult], list, object, bool]:  # noqa: E501
        calls["n"] += 1
        if calls["n"] == 1:
            return first_batch
        return await _execute(*args, **kwargs)

    graph_executor.execute = AsyncMock(side_effect=_execute_dispatch)
    graph_executor.set_retry_policy = MagicMock()
    graph_executor.execution_identity = MagicMock()
    graph_executor.execution_identity.require.return_value = (run_id, mint_attempt_id())
    events = MagicMock()
    events.publish = AsyncMock()
    validation_engine = MagicMock()
    validation_engine.validate.return_value = ValidationResult(valid=True)
    gate = MagicMock()
    gate.supports_scope.return_value = True
    gate.capabilities.revision_policy.max_revisions = max_revisions
    runner = NexusGraphRunner(
        registry=registry,
        graph_executor=graph_executor,
        validation_engine=validation_engine,
        composer=FinalResponseComposer(),
        hitl=MagicMock(),
        events=events,
        finish_task=AsyncMock(),
        finalize_trace=AsyncMock(),
        maybe_checkpoint=AsyncMock(),
        attempt_lifecycle=AttemptLifecycleService(InMemoryAttemptLifecycleStore()),
        execution_terminal=ExecutionTerminalService(InMemoryExecutionTerminalStore()),
        decision_flow_gate=gate,
    )

    queue = list(flow_results)
    evaluations: list[object] = []

    async def _evaluate(_gate: object, request: object) -> SimpleNamespace:
        evaluations.append(request)
        return queue.pop(0)

    monkeypatch.setattr(decision_flow_host, "build_agent_execution_flow_request", lambda **_kw: object())
    monkeypatch.setattr(decision_flow_host, "evaluate_agent_execution_flow", _evaluate)
    monkeypatch.setattr(
        decision_flow_host,
        "decision_flow_result_to_validation_result",
        lambda result: ValidationResult(valid=result.host_action is DecisionFlowHostAction.CONTINUE),
    )

    metric_scope = open_runtime_event_metric_scope_for_tests(task_id=task.task_id, run_id=run_id)
    try:
        with bound_graph_execution_context():
            await runner.run(
                task,
                plan=NexusPlan(task_id=task.task_id, classification="test"),
                graph=graph,
                lifecycle=TaskLifecycle(),
                trace_emitter=MagicMock(spec=TaskTraceEmitter),
                runtime_event_metric_scope=metric_scope,
            )
    finally:
        metric_scope.close()
    return task.state, len(evaluations), node, seen_feedback


@pytest.mark.asyncio
async def test_block_with_revision_budget_reruns_final_node_then_accepts(monkeypatch: pytest.MonkeyPatch) -> None:
    state, evaluations, node, feedback = await _run(
        monkeypatch,
        flow_results=[
            _flow_result(block=True, disposition=DecisionRevisionDisposition.ALLOWED),
            _flow_result(block=False, disposition=DecisionRevisionDisposition.ALLOWED),
        ],
        max_revisions=1,
    )
    assert state is TaskState.COMPLETED
    assert evaluations == 2
    assert feedback == [[_FEEDBACK]]
    assert node.metadata["critic_feedback"] == [_FEEDBACK]


@pytest.mark.asyncio
async def test_block_with_exhausted_revisions_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    state, evaluations, _node, feedback = await _run(
        monkeypatch,
        flow_results=[
            _flow_result(block=True, disposition=DecisionRevisionDisposition.ALLOWED),
            _flow_result(block=True, disposition=DecisionRevisionDisposition.EXHAUSTED),
        ],
        max_revisions=1,
    )
    assert state is TaskState.FAILED
    assert evaluations == 2
    assert len(feedback) == 1


@pytest.mark.asyncio
async def test_zero_revision_budget_never_reruns(monkeypatch: pytest.MonkeyPatch) -> None:
    state, evaluations, _node, feedback = await _run(
        monkeypatch,
        flow_results=[_flow_result(block=True, disposition=DecisionRevisionDisposition.ALLOWED)],
        max_revisions=0,
    )
    assert state is TaskState.FAILED
    assert evaluations == 1
    assert feedback == []
