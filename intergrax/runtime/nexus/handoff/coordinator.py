# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Nexus handoff validation and graph mutation (§42.15, Phase I.4)."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field, JsonValue

from intergrax.contracts.accepted_goal import GoalRevisionRef
from intergrax.contracts.agent_handoff import AgentHandoff
from intergrax.contracts.agent_message import AgentMessage, AgentMessageKind, AgentMessageRefusal
from intergrax.contracts.routable_tier2_agent import AgentRoutingContractError
from intergrax.runtime.nexus.context.shared_task_context import SharedArtifactRefusal, load_shared_task_context
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph, ExecutionNode
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.registry.capability_routing import select_best_routable_agent
from intergrax.runtime.task.agent_capability_intake import task_envelope_from_task_context
from intergrax.runtime.task.task import Task, TaskContext

if TYPE_CHECKING:
    from intergrax.runtime.nexus.context.context_manager import ContextManager
    from intergrax.runtime.nexus.context.shared_task_context import SharedTaskContext

# Structured keys a message may not carry at any depth. Free text is never interpreted.
_PERMISSION_KEYS = frozenset(
    {
        "approval",
        "approvals",
        "effective_permission_scopes",
        "granted_permissions",
        "granted_scopes",
        "grants",
        "permission",
        "permission_scopes",
        "permissions",
        "requested_permission_scopes",
        "scopes",
    }
)
_TOOL_REQUEST_KEYS = frozenset(
    {
        "function_call",
        "tool",
        "tool_call",
        "tool_calls",
        "tool_name",
        "tool_request",
        "tool_requests",
        "tools",
    }
)


# No run budget counts messages, so the bound of one task's log is stated here.
MAX_AGENT_MESSAGES_PER_TASK = 64


class AgentMessageRouteRefusal(StrEnum):
    """Runtime reasons beside ``AgentMessageRefusal``, which is part of the message contract."""

    NO_ACCEPTED_GOAL = "no_accepted_goal"
    MESSAGE_LIMIT_EXCEEDED = "message_limit_exceeded"
    MALFORMED_MESSAGE = "malformed_message"


class AgentMessageRefusedError(ValueError):
    """Raised when a message is not admitted; nothing is persisted."""

    def __init__(self, reason: AgentMessageRefusal | AgentMessageRouteRefusal, detail: str) -> None:
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason


def _content_keys(value: JsonValue) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            keys.add(key.strip().lower().replace("-", "_"))
            keys |= _content_keys(item)
    elif isinstance(value, list):
        for item in value:
            keys |= _content_keys(item)
    return keys


def _replay_body(message: AgentMessage) -> dict[str, object]:
    return message.model_dump(mode="json", exclude={"message_id", "position"})


class HandoffValidationError(ValueError):
    """Raised when a handoff cannot be validated or routed."""


class HandoffValidationResult(BaseModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)
    resolved_agent_id: str | None = None
    # Set when a referenced shared artifact is not this task's; never retried.
    artifact_refusal: SharedArtifactRefusal | None = None


class HandoffCoordinator:
    """
    Validates handoff requests and inserts handoff nodes into the execution graph.

    All cross-agent transfers go through this coordinator — agents never call each other.
    """

    def __init__(
        self,
        registry: AgentRegistryRead,
        *,
        production_mode: bool = False,
    ) -> None:
        self._registry = registry
        self._production_mode = production_mode

    @property
    def production_mode(self) -> bool:
        return self._production_mode

    def validate(
        self,
        handoff: AgentHandoff,
        *,
        from_agent_id: str,
        task: Task | None = None,
    ) -> HandoffValidationResult:
        errors: list[str] = []
        if handoff.from_agent_id != from_agent_id:
            errors.append(f"handoff.from_agent_id mismatch: expected {from_agent_id}, got {handoff.from_agent_id}")

        resolved_agent_id: str | None = None
        try:
            resolved_agent_id = self.resolve_target_agent_id(handoff)
        except HandoffValidationError as exc:
            errors.append(str(exc))

        refusal: SharedArtifactRefusal | None = None
        if task is not None and handoff.artifacts:
            refusal = self._check_artifacts(handoff.artifacts, task, errors)

        return HandoffValidationResult(
            valid=not errors,
            errors=errors,
            resolved_agent_id=resolved_agent_id,
            artifact_refusal=refusal,
        )

    @staticmethod
    def _check_artifacts(labels: list[str], task: Task, errors: list[str]) -> SharedArtifactRefusal | None:
        """Append one error per unusable label; return the first ownership refusal."""
        shared = load_shared_task_context(task)
        if shared is not None and shared.task_id != task.task_id:
            errors.append("shared artifacts refused (foreign_task): the shared context is bound to another task")
            return SharedArtifactRefusal.FOREIGN_TASK
        first: SharedArtifactRefusal | None = None
        for label in labels:
            entry = None if shared is None else shared.artifacts.get(label)
            if entry is None:
                errors.append(f"missing shared artifact: {label}")
                continue
            reason = entry.refusal(tenant_id=task.tenant_id, task_id=task.task_id, accepted_revision=None)
            if reason is not None:
                errors.append(f"shared artifact refused ({reason.value}): {label}")
                first = first or reason
        return first

    def resolve_target_agent_id(self, handoff: AgentHandoff) -> str:
        if handoff.to_agent_id:
            if not self._registry.has(handoff.to_agent_id):
                raise HandoffValidationError(f"unknown target agent: {handoff.to_agent_id}")
            if self._production_mode and not self._registry.is_routable(
                handoff.to_agent_id,
                production_mode=True,
            ):
                raise HandoffValidationError(f"target agent not routable in production: {handoff.to_agent_id}")
            return handoff.to_agent_id

        if handoff.to_capability:
            capability = handoff.to_capability
            matches = self._registry.find_by_capability(
                capability,
                production_mode=self._production_mode,
            )
            if not matches:
                raise HandoffValidationError(f"no agent registered for capability: {capability}")
            context = TaskContext(capability=capability)
            envelope = task_envelope_from_task_context(context)
            try:
                route = select_best_routable_agent(
                    capability=capability,
                    envelope=envelope,
                    candidates=matches,
                )
            except AgentRoutingContractError as exc:
                raise HandoffValidationError(str(exc)) from exc
            if route.selected is None:
                raise HandoffValidationError(f"no routable agent for capability: {capability}")
            return route.selected.get_contract().id

        raise HandoffValidationError("handoff requires to_agent_id or to_capability")

    def apply_to_graph(
        self,
        graph: ExecutionGraph,
        handoff: AgentHandoff,
        *,
        from_node_id: str,
        resolved_agent_id: str,
    ) -> ExecutionNode:
        node_id = f"handoff_{handoff.handoff_id}"
        if any(node.node_id == node_id for node in graph.nodes):
            raise HandoffValidationError(f"handoff node already exists: {node_id}")

        node = ExecutionNode(
            node_id=node_id,
            agent_id=resolved_agent_id,
            capability=handoff.to_capability,
            description=handoff.reason or f"handoff from {handoff.from_agent_id}",
            depends_on=[from_node_id],
            metadata={
                "handoff_id": handoff.handoff_id,
                "handoff_from_agent": handoff.from_agent_id,
                "handoff_payload": dict(handoff.payload),
                "required_validation": list(handoff.required_validation),
            },
        )
        graph.nodes.append(node)
        return node

    def route_message(
        self,
        message: AgentMessage,
        *,
        task: Task,
        graph: ExecutionGraph,
        context: ContextManager,
        from_agent_id: str,
        execution_id: str,
        accepted_revision: GoalRevisionRef,
    ) -> SharedTaskContext:
        """Admit one typed message and persist it through the context owner, or refuse it.

        ``task``, ``graph``, ``from_agent_id``, ``execution_id`` and ``accepted_revision`` come
        from the runtime, never from the message. Admission of a message admits no work.
        """
        shared = context.ensure_shared_context(task)
        self._admit_message_binding(
            message,
            task=task,
            graph=graph,
            from_agent_id=from_agent_id,
            execution_id=execution_id,
            accepted_revision=accepted_revision,
        )
        self._admit_message_content(message)
        self._admit_message_history(message, shared.messages, graph)
        if len(shared.messages) >= MAX_AGENT_MESSAGES_PER_TASK:
            raise AgentMessageRefusedError(AgentMessageRouteRefusal.MESSAGE_LIMIT_EXCEEDED, task.task_id)
        return context.append_message(task, message, expected_version=shared.version)

    def _admit_message_binding(
        self,
        message: AgentMessage,
        *,
        task: Task,
        graph: ExecutionGraph,
        from_agent_id: str,
        execution_id: str,
        accepted_revision: GoalRevisionRef,
    ) -> None:
        if message.tenant_id != task.tenant_id:
            raise AgentMessageRefusedError(AgentMessageRefusal.FOREIGN_TENANT, "tenant differs from the task")
        if message.execution_id != execution_id or graph.task_id != task.task_id:
            raise AgentMessageRefusedError(AgentMessageRefusal.FOREIGN_EXECUTION, "not the active execution")
        participants = {
            node.agent_id
            for node in graph.nodes
            if node.agent_id
            and self._registry.has(node.agent_id)
            and self._registry.is_routable(node.agent_id, production_mode=self._production_mode)
        }
        if message.sender_agent_id != from_agent_id or from_agent_id not in participants:
            raise AgentMessageRefusedError(AgentMessageRefusal.FOREIGN_SENDER, message.sender_agent_id)
        if message.recipient_agent_id not in participants:
            raise AgentMessageRefusedError(AgentMessageRefusal.FOREIGN_RECIPIENT, message.recipient_agent_id)
        if message.revision != accepted_revision:
            stale = (
                message.revision.goal_id == accepted_revision.goal_id
                and message.revision.revision < accepted_revision.revision
            )
            raise AgentMessageRefusedError(
                AgentMessageRefusal.STALE_REVISION if stale else AgentMessageRefusal.FOREIGN_REVISION,
                f"revision {message.revision.revision} of {message.revision.goal_id}",
            )

    def _admit_message_content(self, message: AgentMessage) -> None:
        keys = _content_keys(message.content)
        if keys & _PERMISSION_KEYS:
            raise AgentMessageRefusedError(
                AgentMessageRefusal.PERMISSION_BEARING_CONTENT,
                ", ".join(sorted(keys & _PERMISSION_KEYS)),
            )
        if keys & _TOOL_REQUEST_KEYS:
            raise AgentMessageRefusedError(
                AgentMessageRefusal.TOOL_REQUEST_CONTENT,
                ", ".join(sorted(keys & _TOOL_REQUEST_KEYS)),
            )

    def _admit_message_history(
        self,
        message: AgentMessage,
        history: list[AgentMessage],
        graph: ExecutionGraph,
    ) -> None:
        by_id = {recorded.message_id: recorded for recorded in history}
        recorded = by_id.get(message.message_id)
        if recorded is not None:
            raise AgentMessageRefusedError(
                AgentMessageRefusal.DUPLICATE if recorded == message else AgentMessageRefusal.REPLAYED,
                message.message_id,
            )
        body = _replay_body(message)
        if any(_replay_body(item) == body for item in history):
            raise AgentMessageRefusedError(AgentMessageRefusal.REPLAYED, "same body under a new message id")
        expected = history[-1].position + 1 if history else 1
        if message.position != expected:
            raise AgentMessageRefusedError(
                AgentMessageRefusal.OUT_OF_ORDER,
                f"position {message.position}, expected {expected}",
            )

        cause = by_id.get(message.causation_id)
        if message.kind is AgentMessageKind.ANSWER:
            if (
                cause is None
                or cause.kind is not AgentMessageKind.QUESTION
                or cause.execution_id != message.execution_id
                or cause.revision != message.revision
                or cause.correlation_id != message.correlation_id
                or cause.sender_agent_id != message.recipient_agent_id
                or cause.recipient_agent_id != message.sender_agent_id
            ):
                raise AgentMessageRefusedError(AgentMessageRefusal.ANSWER_WITHOUT_QUESTION, message.causation_id)
        elif cause is None and all(node.node_id != message.causation_id for node in graph.nodes):
            raise AgentMessageRefusedError(AgentMessageRefusal.UNKNOWN_CAUSE, message.causation_id)

        if message.kind is AgentMessageKind.HANDOFF_REFERENCE and not any(
            node.node_id == f"handoff_{message.handoff_id}"
            and node.agent_id == message.recipient_agent_id
            and node.metadata.get("handoff_from_agent") == message.sender_agent_id
            for node in graph.nodes
        ):
            raise AgentMessageRefusedError(AgentMessageRefusal.UNKNOWN_HANDOFF, message.handoff_id)
