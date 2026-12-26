# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Turn the messages an accepted agent result proposes into routed ``AgentMessage`` records (IIS-W4-04).

An agent proposes under ``structured_data[AGENT_MESSAGES_STRUCTURED_KEY]``: a list of objects with
``kind``, ``recipient_agent_id``, ``correlation_id``, ``content`` and optionally ``causation_id``
(default: the sending node) and ``handoff_id``. Every other field of the message is the runtime's.
"""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING

from pydantic import ValidationError

from intergrax.contracts.accepted_goal import GoalRevisionRef
from intergrax.contracts.acp_metadata_keys import AcpStructuredDataKey
from intergrax.contracts.agent_message import AgentMessage
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph, ExecutionNode
from intergrax.runtime.nexus.handoff.coordinator import (
    MAX_AGENT_MESSAGES_PER_TASK,
    AgentMessageRefusedError,
    AgentMessageRouteRefusal,
    HandoffCoordinator,
)
from intergrax.runtime.task.task import Task

if TYPE_CHECKING:
    from intergrax.runtime.nexus.context.context_manager import ContextManager

AGENT_MESSAGES_STRUCTURED_KEY = AcpStructuredDataKey.AGENT_MESSAGES.value
AGENT_MESSAGE_REFUSALS_NODE_KEY = "agent_message_refusals"

_PROPOSAL_KEYS = frozenset({"causation_id", "content", "correlation_id", "handoff_id", "kind", "recipient_agent_id"})


def _message_id(execution_id: str, node_id: str, revision: GoalRevisionRef, index: int) -> str:
    """Stable across a replay of the node, so the same emission is never admitted twice."""
    seed = "\x1f".join((execution_id, node_id, revision.goal_id, str(revision.revision), str(index)))
    return f"msg_{sha256(seed.encode('utf-8')).hexdigest()[:32]}"


def route_proposed_messages(
    proposals: object,
    *,
    coordinator: HandoffCoordinator,
    context: ContextManager,
    task: Task,
    graph: ExecutionGraph,
    node: ExecutionNode,
    sender_agent_id: str,
    execution_id: str,
    accepted_revision: GoalRevisionRef | None,
) -> list[dict[str, str | int]]:
    """Route each proposal and return the refusals, as index and reason only (never content)."""
    if not isinstance(proposals, list):
        return [{"index": 0, "reason": AgentMessageRouteRefusal.MALFORMED_MESSAGE.value}]
    refusals: list[dict[str, str | int]] = []
    for index, proposal in enumerate(proposals[:MAX_AGENT_MESSAGES_PER_TASK]):
        if accepted_revision is None:
            refusals.append({"index": index, "reason": AgentMessageRouteRefusal.NO_ACCEPTED_GOAL.value})
            continue
        if not isinstance(proposal, dict) or not set(proposal) <= _PROPOSAL_KEYS:
            refusals.append({"index": index, "reason": AgentMessageRouteRefusal.MALFORMED_MESSAGE.value})
            continue
        history = context.ensure_shared_context(task).messages
        try:
            message = AgentMessage.model_validate(
                {
                    "causation_id": node.node_id,
                    **proposal,
                    "message_id": _message_id(execution_id, node.node_id, accepted_revision, index),
                    "sender_agent_id": sender_agent_id,
                    "tenant_id": task.tenant_id,
                    "execution_id": execution_id,
                    "revision": accepted_revision,
                    "position": history[-1].position + 1 if history else 1,
                }
            )
        except ValidationError:
            refusals.append({"index": index, "reason": AgentMessageRouteRefusal.MALFORMED_MESSAGE.value})
            continue
        try:
            coordinator.route_message(
                message,
                task=task,
                graph=graph,
                context=context,
                from_agent_id=sender_agent_id,
                execution_id=execution_id,
                accepted_revision=accepted_revision,
            )
        except AgentMessageRefusedError as refusal:
            refusals.append({"index": index, "reason": refusal.reason.value})
    if len(proposals) > MAX_AGENT_MESSAGES_PER_TASK:
        refusals.append(
            {"index": MAX_AGENT_MESSAGES_PER_TASK, "reason": AgentMessageRouteRefusal.MESSAGE_LIMIT_EXCEEDED.value}
        )
    return refusals
