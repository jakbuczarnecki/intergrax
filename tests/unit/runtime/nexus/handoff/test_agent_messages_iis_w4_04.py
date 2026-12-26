# © Artur Czarnecki. All rights reserved.

"""IIS-W4-04 — typed messages: participant, revision, ordering and content admission."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.contracts.accepted_goal import GoalRevisionRef, mint_accepted_goal_id
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_handoff import AgentHandoff
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
from intergrax.contracts.agent_message import AgentMessage, AgentMessageKind, AgentMessageRefusal
from intergrax.contracts.agent_run import AgentRunRequest, AgentRunResult
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.contracts.task_envelope import TaskEnvelope
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph, ExecutionNode
from intergrax.runtime.nexus.handoff import AgentMessageRefusedError, HandoffCoordinator
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

pytestmark = pytest.mark.unit

_GOAL = mint_accepted_goal_id()
_REVISION = GoalRevisionRef(goal_id=_GOAL, revision=2, digest="sha256:" + "a" * 64)


class _Agent:
    def __init__(self, agent_id: str) -> None:
        self._contract = AgentContract(
            id=agent_id,
            name=agent_id,
            description=agent_id,
            capabilities=["talk"],
            lifecycle_state=AgentLifecycleState.PRODUCTION,
        )

    def get_contract(self) -> AgentContract:
        return self._contract

    async def run(self, request: AgentRunRequest) -> AgentRunResult:
        raise NotImplementedError("messages only")

    def can_handle(self, task: TaskEnvelope) -> CapabilityMatchResult:
        return CapabilityMatchResult(matched=True)


class _Run:
    def __init__(self) -> None:
        registry = AgentRegistry()
        for agent_id in ("asker", "expert", "bystander"):
            registry.register(_Agent(agent_id))
        self.coordinator = HandoffCoordinator(registry)
        self.context = ContextManager()
        self.task = Task(tenant_id="t1", user_id="u1", message="talk", context=TaskContext())
        self.execution_id = mint_execution_id()
        self.graph = ExecutionGraph(
            graph_id="g1",
            task_id=self.task.task_id,
            nodes=[
                ExecutionNode(node_id="n_ask", agent_id="asker"),
                ExecutionNode(node_id="n_expert", agent_id="expert"),
            ],
        )

    def message(self, **overrides: Any) -> AgentMessage:
        values: dict[str, Any] = {
            "kind": AgentMessageKind.QUESTION,
            "sender_agent_id": "asker",
            "recipient_agent_id": "expert",
            "tenant_id": "t1",
            "execution_id": self.execution_id,
            "correlation_id": "c1",
            "causation_id": "n_ask",
            "revision": _REVISION,
            "position": 1,
            "content": {"text": "which source?"},
        }
        values.update(overrides)
        return AgentMessage(**values)

    def route(self, message: AgentMessage) -> None:
        self.coordinator.route_message(
            message,
            task=self.task,
            graph=self.graph,
            context=self.context,
            from_agent_id=message.sender_agent_id,
            execution_id=self.execution_id,
            accepted_revision=_REVISION,
        )

    def refused(self, message: AgentMessage) -> AgentMessageRefusal:
        with pytest.raises(AgentMessageRefusedError) as caught:
            self.route(message)
        return caught.value.reason


def _answer(run: _Run, question: AgentMessage, **overrides: Any) -> AgentMessage:
    values: dict[str, Any] = {
        "kind": AgentMessageKind.ANSWER,
        "sender_agent_id": "expert",
        "recipient_agent_id": "asker",
        "causation_id": question.message_id,
        "position": 2,
        "content": {"text": "the report", "evidence": ["art_1"]},
    }
    values.update(overrides)
    return run.message(**values)


def test_question_and_answer_are_persisted_and_delivered_to_the_recipient_only() -> None:
    run = _Run()
    question = run.message()
    answer = _answer(run, question)

    run.route(question)
    run.route(answer)

    assert run.context.messages_for(run.task, "expert") == (question,)
    assert run.context.messages_for(run.task, "asker") == (answer,)
    assert run.context.messages_for(run.task, "bystander") == ()


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"tenant_id": "t2"}, AgentMessageRefusal.FOREIGN_TENANT),
        ({"execution_id": mint_execution_id()}, AgentMessageRefusal.FOREIGN_EXECUTION),
        ({"sender_agent_id": "bystander"}, AgentMessageRefusal.FOREIGN_SENDER),
        ({"recipient_agent_id": "bystander"}, AgentMessageRefusal.FOREIGN_RECIPIENT),
        (
            {"revision": GoalRevisionRef(goal_id=_GOAL, revision=1, digest="sha256:" + "b" * 64)},
            AgentMessageRefusal.STALE_REVISION,
        ),
        (
            {"revision": GoalRevisionRef(goal_id=_GOAL, revision=2, digest="sha256:" + "b" * 64)},
            AgentMessageRefusal.FOREIGN_REVISION,
        ),
        ({"position": 2}, AgentMessageRefusal.OUT_OF_ORDER),
        ({"causation_id": "nothing"}, AgentMessageRefusal.UNKNOWN_CAUSE),
        ({"kind": AgentMessageKind.ANSWER}, AgentMessageRefusal.ANSWER_WITHOUT_QUESTION),
        ({"content": {"data": {"Permission-Scopes": ["x"]}}}, AgentMessageRefusal.PERMISSION_BEARING_CONTENT),
        ({"content": {"items": [{"tool_call": {}}]}}, AgentMessageRefusal.TOOL_REQUEST_CONTENT),
        (
            {"kind": AgentMessageKind.HANDOFF_REFERENCE, "handoff_id": "ho_missing"},
            AgentMessageRefusal.UNKNOWN_HANDOFF,
        ),
    ],
)
def test_inadmissible_message_is_refused_and_not_persisted(
    overrides: dict[str, Any],
    reason: AgentMessageRefusal,
) -> None:
    run = _Run()

    assert run.refused(run.message(**overrides)) is reason
    assert run.context.messages_for(run.task, "expert") == ()


def test_duplicate_and_replayed_messages_are_refused() -> None:
    run = _Run()
    question = run.message()
    run.route(question)

    assert run.refused(question) is AgentMessageRefusal.DUPLICATE
    assert run.refused(run.message(position=2)) is AgentMessageRefusal.REPLAYED
    reused = run.message(message_id=question.message_id, position=2, content={"text": "other"})
    assert run.refused(reused) is AgentMessageRefusal.REPLAYED


def test_handoff_reference_binds_the_applied_handoff_node() -> None:
    run = _Run()
    handoff = AgentHandoff(from_agent_id="asker", to_agent_id="expert")
    run.coordinator.apply_to_graph(run.graph, handoff, from_node_id="n_ask", resolved_agent_id="expert")
    reference = run.message(kind=AgentMessageKind.HANDOFF_REFERENCE, handoff_id=handoff.handoff_id)

    run.route(reference)

    assert run.context.messages_for(run.task, "expert") == (reference,)


def test_messages_are_not_part_of_the_agent_task_copy() -> None:
    run = _Run()
    run.route(run.message())
    bundle = run.context.build_agent_context(run.task, run.graph.nodes[0], {})

    copy = run.context.apply_to_task(run.task, bundle)

    assert copy.metadata["shared_task_context"]["messages"] == []
    assert len(run.context.messages_for(run.task, "expert")) == 1
