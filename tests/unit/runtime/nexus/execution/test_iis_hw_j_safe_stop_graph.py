# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08: after a safe stop the graph starts no other role, revision or message."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    require_active_execution_id,
)
from intergrax.contracts.runtime_policy import EnforcementLevel, PolicyAction, PolicyDecision
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.interrupts.handler import GovernanceResolution, recorded_stop_reason
from intergrax.runtime.nexus.agents.runtime_answer_mapping import runtime_answer_to_agent_result
from intergrax.runtime.nexus.execution.evaluator_loop_metadata import tag_node_evaluator_loop
from intergrax.runtime.nexus.execution.evaluator_loop_spec import EvaluatorLoopSpec
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.handoff.agent_message_routing import AGENT_MESSAGES_STRUCTURED_KEY
from intergrax.runtime.nexus.responses.response_schema import RuntimeAnswer
from intergrax.runtime.nexus.retry.retry_engine import RetryEngine, RetryPolicy
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_state import ControlledStopReason

from echo.contract import build_agent_contract
from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]

_DENIAL = PolicyDecision(action=PolicyAction.DENY, reason="forbidden")
_BUDGET = PolicyDecision(
    action=PolicyAction.ESCALATE,
    reason="interrupt_budget_exceeded",
    enforcement_level=EnforcementLevel.MANDATORY,
    policy_rule_id="default.interrupt_budget",
)
_ALLOW = PolicyDecision(action=PolicyAction.ALLOW, reason="allowed")
_SAFE_STOPS = [(_DENIAL, ControlledStopReason.DENIED), (_BUDGET, ControlledStopReason.BUDGET_EXHAUSTED)]


class _Agent(EchoAgent):
    def __init__(self, agent_id: str) -> None:
        super().__init__()
        self._contract = build_agent_contract().model_copy(update={"id": agent_id})

    def get_contract(self) -> AgentContract:
        return self._contract


async def _run(
    monkeypatch: pytest.MonkeyPatch,
    graph: ExecutionGraph,
    agents: tuple[str, ...],
    policy: PolicyDecision,
) -> tuple[list[str], Task]:
    """Every execution fails under ``policy``; return who ran and the task."""
    registry = AgentRegistry()
    for agent_id in agents:
        registry.register(_Agent(agent_id))
    calls: list[str] = []

    async def _execute(self: StrategyExecutionRouter, request: object) -> object:
        runtime_request = request.input  # type: ignore[attr-defined]
        calls.append(runtime_request.agent_id)
        resolution = GovernanceResolution(
            policy_decision=policy,
            agent_decision=AgentDecision(type=AgentDecisionType.CONTINUE),
        )
        # An allowed decision fails for an ordinary reason: the answer does not validate.
        result: AgentExecutionResult = runtime_answer_to_agent_result(
            RuntimeAnswer(run_id=str(mint_run_id()), answer="no"),
            agent_id=runtime_request.agent_id,
            valid=False,
            validation_errors=["boom"],
            governance=resolution,
        )
        result.structured_data[AGENT_MESSAGES_STRUCTURED_KEY] = [
            {"kind": "question", "recipient_agent_id": "beta", "correlation_id": "c1", "content": {"text": "q"}},
        ]
        return SimpleNamespace(output=result)

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    executor = GraphExecutor(
        registry,
        retry_engine=RetryEngine(registry, policy=RetryPolicy(retry_alternate_agent=False)),
    )
    task = Task(tenant_id="t1", user_id="u1", message="stop", context=TaskContext(capability="echo.basic"))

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

    await ExecutionBoundary(
        _GraphDelegate(),
        identity=ExecutionIdentityBinding(
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
        authority=ParentExecutionAuthority.unknown(),
    ).execute(None)
    return calls, task


def _node(node_id: str = "a", depends_on: list[str] | None = None) -> ExecutionNode:
    return ExecutionNode(node_id=node_id, agent_id="alpha", capability="echo.basic", depends_on=depends_on or [])


def _graph(*nodes: ExecutionNode) -> ExecutionGraph:
    return ExecutionGraph(graph_id="g1", task_id="task1", nodes=list(nodes))


@pytest.mark.asyncio
@pytest.mark.parametrize(("policy", "reason"), _SAFE_STOPS)
async def test_safe_stop_starts_no_other_role(
    monkeypatch: pytest.MonkeyPatch,
    policy: PolicyDecision,
    reason: ControlledStopReason,
) -> None:
    node = _node()

    calls, _ = await _run(monkeypatch, _graph(node), ("alpha", "beta"), policy)

    assert calls == ["alpha"]
    assert node.status is ExecutionNodeStatus.FAILED
    assert node.execution_result is not None
    assert recorded_stop_reason(node.execution_result) is reason


@pytest.mark.asyncio
async def test_ordinary_failure_is_still_taken_over(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, _ = await _run(monkeypatch, _graph(_node()), ("alpha", "beta"), _ALLOW)

    assert calls == ["alpha", "beta"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("policy", "expected"), [(_DENIAL, 1), (_BUDGET, 1), (_ALLOW, 2)])
async def test_revision_runs_only_after_an_ordinary_failure(
    monkeypatch: pytest.MonkeyPatch,
    policy: PolicyDecision,
    expected: int,
) -> None:
    node = _node()
    tag_node_evaluator_loop(node, EvaluatorLoopSpec(max_iterations=2, revise_node_id="a"))

    calls, _ = await _run(monkeypatch, _graph(node), ("alpha",), policy)

    assert calls == ["alpha"] * expected


@pytest.mark.asyncio
async def test_denied_node_sends_no_message_and_starts_no_dependent(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()

    calls, task = await _run(monkeypatch, _graph(node, _node("b", ["a"])), ("alpha", "beta"), _DENIAL)

    assert calls == ["alpha"]
    assert not (task.metadata.get("shared_task_context") or {}).get("messages")
    assert node.execution_result is not None
    assert recorded_stop_reason(node.execution_result) is ControlledStopReason.DENIED
