# © Artur Czarnecki. All rights reserved.

"""IIS-HW-K: typed agent messages are sent and received inside one graph run."""

from __future__ import annotations

import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from intergrax.agents.agent_contract import Agent
from intergrax.contracts.accepted_goal import GoalRevisionRef, mint_accepted_goal_id
from intergrax.contracts.acp_metadata_keys import AcpMetadataKey
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.agent_step_context import AgentStepContext
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    require_active_execution_id,
)
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.contracts.task_envelope import TaskEnvelope
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.nexus.context.context_manager import AGENT_STATEMENTS_HEADING
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.handoff.agent_message_routing import (
    AGENT_MESSAGE_REFUSALS_NODE_KEY,
    AGENT_MESSAGES_STRUCTURED_KEY,
)
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.contract import build_agent_contract
from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]

_GOAL = mint_accepted_goal_id()
_TASK_ID = mint_task_id()
_REVISION = GoalRevisionRef(goal_id=_GOAL, revision=2, digest="sha256:" + "a" * 64)
_OLD_REVISION = GoalRevisionRef(goal_id=_GOAL, revision=1, digest="sha256:" + "b" * 64)

# node_id -> proposals, built from the statements the node was given.
_Script = dict[str, Callable[[list[dict[str, Any]]], list[dict[str, Any]]]]


class _Agent(EchoAgent):
    def __init__(self, agent_id: str) -> None:
        super().__init__()
        self._contract = build_agent_contract().model_copy(update={"id": agent_id})

    def get_contract(self) -> AgentContract:
        return self._contract


def _statements(message: str) -> list[dict[str, Any]]:
    _, found, block = message.partition(AGENT_STATEMENTS_HEADING)
    if not found:
        return []
    return [json.loads(line) for line in block.splitlines() if line.startswith("{")]


def _graph(*steps: tuple[str, str, list[str]]) -> ExecutionGraph:
    nodes = [
        ExecutionNode(node_id=node_id, agent_id=agent_id, capability="echo.basic", depends_on=depends_on)
        for node_id, agent_id, depends_on in steps
    ]
    return ExecutionGraph(graph_id="g1", task_id=_TASK_ID, nodes=nodes)


def _task(revision: GoalRevisionRef | None = _REVISION) -> Task:
    return Task(
        task_id=_TASK_ID,
        tenant_id="t1",
        user_id="u1",
        message="talk",
        context=TaskContext(capability="echo.basic"),
        accepted_goal_ref=revision,
    )


async def _run(
    monkeypatch: pytest.MonkeyPatch,
    graph: ExecutionGraph,
    task: Task,
    script: _Script,
    *,
    goal: GoalRevisionRef | None = _REVISION,
    replay: str = "",
) -> dict[str, list[dict[str, Any]]]:
    """Run the graph with scripted results; return what each node was told."""
    seen: dict[str, list[dict[str, Any]]] = {}

    async def _execute(self: StrategyExecutionRouter, request: object) -> object:
        runtime_request = request.input  # type: ignore[attr-defined]
        node_id = runtime_request.metadata["graph_node_id"]
        statements = _statements(runtime_request.message)
        seen[node_id] = statements
        data: dict[str, Any] = {"answer": "done"}
        if node_id in script:
            data[AGENT_MESSAGES_STRUCTURED_KEY] = script[node_id](statements)
        return SimpleNamespace(
            output=AgentExecutionResult(
                agent_id=runtime_request.agent_id,
                run_id=str(mint_run_id()),
                status=AgentExecutionStatus.COMPLETED,
                summary="done",
                structured_data=data,
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    await _drive([_Agent(agent_id) for agent_id in ("asker", "expert", "bystander")], graph, task, goal, replay)
    return seen


async def _drive(
    agents: list[Agent],
    graph: ExecutionGraph,
    task: Task,
    goal: GoalRevisionRef | None = _REVISION,
    replay: str = "",
) -> None:
    """Run the graph inside one execution boundary, then ``replay`` one node if named."""
    registry = AgentRegistry()
    for agent in agents:
        registry.register(agent)
    executor = GraphExecutor(registry)

    class _GraphDelegate:
        async def execute(self, _request: object) -> object:
            token = None
            if peek_active_execution_budget() is None:
                token = bind_root_execution_budget(
                    execution_id=require_active_execution_id(),
                    ledger=create_execution_budget_ledger(None),
                )
            try:
                await executor.execute(graph, task, current_goal_ref=lambda: goal)
                if replay:
                    node = next(node for node in graph.nodes if node.node_id == replay)
                    node.status = ExecutionNodeStatus.PENDING
                    node.execution_result = None
                    # The checkpoint would restore the node as completed; drop it so the node runs again.
                    task.runtime.orchestration.runtime_checkpoint = None
                    await executor.execute(graph, task, current_goal_ref=lambda: goal)
                return None
            finally:
                if token is not None:
                    reset_active_execution_budget(token)

    governance_token = bind_active_execution_governance_identity(
        ActiveExecutionGovernanceIdentity(tenant_id=task.tenant_id, workspace_id="ws-test", principal_id="u1"),
    )
    try:
        await ExecutionBoundary(
            _GraphDelegate(),
            identity=ExecutionIdentityBinding(
                run_id=mint_run_id(),
                attempt_id=mint_attempt_id(),
                execution_id=mint_execution_id(),
            ),
            authority=ParentExecutionAuthority.unknown(),
        ).execute(None)
    finally:
        reset_active_execution_governance_identity(governance_token)


def _say(kind: str, recipient: str, **fields: Any) -> dict[str, Any]:
    return {
        "kind": kind,
        "recipient_agent_id": recipient,
        "correlation_id": "c1",
        "content": {"text": kind},
        **fields,
    }


def _asks(_statements_seen: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_say("question", "expert")]


def _log(task: Task) -> list[dict[str, Any]]:
    shared = task.metadata.get("shared_task_context") or {}
    return list(shared.get("messages", []))


def _node(graph: ExecutionGraph, node_id: str) -> ExecutionNode:
    return next(node for node in graph.nodes if node.node_id == node_id)


@pytest.mark.asyncio
async def test_question_answer_and_critique_travel_between_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph(("n1", "asker", []), ("n2", "expert", ["n1"]), ("n3", "asker", ["n2"]))
    script: _Script = {
        "n1": _asks,
        "n2": lambda told: [
            _say("answer", "asker", causation_id=told[0]["message_id"]),
            _say("critique", "asker", causation_id=told[0]["message_id"]),
        ],
    }

    seen = await _run(monkeypatch, graph, _task(), script)

    assert [(s["kind"], s["from_agent"]) for s in seen["n2"]] == [("question", "asker")]
    assert [(s["kind"], s["from_agent"]) for s in seen["n3"]] == [("answer", "expert"), ("critique", "expert")]
    assert AGENT_MESSAGE_REFUSALS_NODE_KEY not in _node(graph, "n2").metadata


@pytest.mark.asyncio
async def test_non_recipient_sees_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph(("n1", "asker", []), ("n2", "expert", ["n1"]), ("n3", "bystander", ["n1"]))

    seen = await _run(monkeypatch, graph, _task(), {"n1": _asks})

    assert seen["n3"] == []
    result = _node(graph, "n1").execution_result
    assert result is not None
    assert AGENT_MESSAGES_STRUCTURED_KEY not in result.structured_data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("proposal", "reason"),
    [
        (_say("question", "stranger"), "foreign_recipient"),
        (_say("question", "expert", sender_agent_id="bystander"), "malformed_message"),
        (_say("question", "expert", tenant_id="t2"), "malformed_message"),
        (_say("question", "expert", content={"permission_scopes": ["secret"]}), "permission_bearing_content"),
    ],
)
async def test_refused_message_keeps_the_senders_work(
    monkeypatch: pytest.MonkeyPatch,
    proposal: dict[str, Any],
    reason: str,
) -> None:
    graph = _graph(("n1", "asker", []), ("n2", "expert", ["n1"]))
    task = _task()

    seen = await _run(monkeypatch, graph, task, {"n1": lambda _told: [proposal]})

    node = _node(graph, "n1")
    assert node.status is ExecutionNodeStatus.COMPLETED
    assert node.metadata[AGENT_MESSAGE_REFUSALS_NODE_KEY] == [{"index": 0, "reason": reason}]
    assert seen["n2"] == []
    assert _log(task) == []


@pytest.mark.asyncio
async def test_statement_of_an_older_revision_is_not_delivered(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph(("n1", "asker", []), ("n2", "expert", ["n1"]))

    seen = await _run(monkeypatch, graph, _task(), {"n1": _asks}, goal=_OLD_REVISION)

    assert seen["n2"] == []


@pytest.mark.asyncio
async def test_replayed_node_does_not_send_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph(("n1", "asker", []), ("n2", "expert", ["n1"]))
    task = _task()

    await _run(monkeypatch, graph, task, {"n1": _asks}, replay="n1")

    assert len(_log(task)) == 1
    assert _node(graph, "n1").metadata[AGENT_MESSAGE_REFUSALS_NODE_KEY] == [{"index": 0, "reason": "replayed"}]


@pytest.mark.asyncio
async def test_run_without_a_goal_carries_no_message(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph(("n1", "asker", []), ("n2", "expert", ["n1"]))
    task = _task(None)

    await _run(monkeypatch, graph, task, {"n1": _asks}, goal=None)

    assert _log(task) == []
    assert _node(graph, "n1").metadata[AGENT_MESSAGE_REFUSALS_NODE_KEY] == [{"index": 0, "reason": "no_accepted_goal"}]


class _AcpTalker(EchoAgent):
    """A real typed-session agent: proposes on the output of its final step."""

    def __init__(self, agent_id: str, proposals: list[dict[str, Any]] | None = None) -> None:
        super().__init__()
        self._contract = build_agent_contract().model_copy(update={"id": agent_id})
        self._proposals = proposals
        self.told: list[dict[str, Any]] = []

    def get_contract(self) -> AgentContract:
        return self._contract

    async def act(self, step_ctx: AgentStepContext, reasoning: object) -> dict[str, object]:
        _ = reasoning
        self.told = _statements(self.read_run_input(step_ctx))
        output: dict[str, object] = {"summary": "done", "answer": "done", "run_id": step_ctx.run_id}
        if self._proposals is not None:
            output[AGENT_MESSAGES_STRUCTURED_KEY] = self._proposals
        return output


class _UaepTalker(Agent):
    """A real step-protocol agent: proposes on ``StepOutput.data`` of its final step."""

    def __init__(self, agent_id: str, proposals: list[dict[str, Any]] | None = None) -> None:
        self._contract = build_agent_contract().model_copy(update={"id": agent_id})
        self._proposals = proposals
        self.told: list[dict[str, Any]] = []

    def get_contract(self) -> AgentContract:
        return self._contract

    def can_handle(self, task: TaskEnvelope) -> Any:
        return EchoAgent().can_handle(task)

    async def run(self, request: object) -> Any:
        raise NotImplementedError("runs as UAEP steps")

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        self.told = _statements(request.message)
        return EchoAgent().build_context(request)

    def get_steps(self, context: RuntimeExecutionContext) -> list[AgentStep]:
        return [AgentStep(step_id="talk", step_name="talk")]

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        data: dict[str, Any] = {}
        if self._proposals is not None:
            data[AGENT_MESSAGES_STRUCTURED_KEY] = self._proposals
        return StepOutput(step_id=step.step_id, summary="done", data=data)


_REAL_AGENTS = pytest.mark.parametrize(
    ("agent_type", "metadata"),
    [(_AcpTalker, {AcpMetadataKey.SESSION_ENABLED: True}), (_UaepTalker, {})],
    ids=["acp", "uaep"],
)


@pytest.mark.asyncio
@_REAL_AGENTS
async def test_real_agent_proposal_reaches_the_recipient(
    agent_type: type[_AcpTalker] | type[_UaepTalker],
    metadata: dict[str, Any],
) -> None:
    graph = _graph(("n1", "asker", []), ("n2", "expert", ["n1"]))
    task = _task()
    task.metadata.update(metadata)
    asker = agent_type("asker", [_say("question", "expert")])
    expert = agent_type("expert")

    await _drive([asker, expert], graph, task)

    assert [(s["kind"], s["from_agent"]) for s in expert.told] == [("question", "asker")]
    result = _node(graph, "n1").execution_result
    assert result is not None
    assert AGENT_MESSAGES_STRUCTURED_KEY not in result.structured_data
    assert AGENT_MESSAGES_STRUCTURED_KEY not in result.summary


@pytest.mark.asyncio
@_REAL_AGENTS
async def test_real_agent_without_proposals_sends_nothing(
    agent_type: type[_AcpTalker] | type[_UaepTalker],
    metadata: dict[str, Any],
) -> None:
    graph = _graph(("n1", "asker", []), ("n2", "expert", ["n1"]))
    task = _task()
    task.metadata.update(metadata)
    expert = agent_type("expert")

    await _drive([agent_type("asker"), expert], graph, task)

    node = _node(graph, "n1")
    assert node.status is ExecutionNodeStatus.COMPLETED
    assert AGENT_MESSAGE_REFUSALS_NODE_KEY not in node.metadata
    assert expert.told == []
    assert _log(task) == []
