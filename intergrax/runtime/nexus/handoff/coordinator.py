# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Nexus handoff validation and graph mutation (§42.15, Phase I.4)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from intergrax.contracts.agent_handoff import AgentHandoff
from intergrax.contracts.routable_tier2_agent import AgentRoutingContractError
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph, ExecutionNode
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.registry.capability_routing import select_best_routable_agent
from intergrax.runtime.task.agent_capability_intake import task_envelope_from_task_context
from intergrax.runtime.task.task import Task, TaskContext


class HandoffValidationError(ValueError):
    """Raised when a handoff cannot be validated or routed."""


class HandoffValidationResult(BaseModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)
    resolved_agent_id: str | None = None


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

        if task is not None and handoff.artifacts:
            shared = task.metadata.get("shared_task_context") or {}
            artifacts = shared.get("artifacts") if isinstance(shared, dict) else {}
            for label in handoff.artifacts:
                if not isinstance(artifacts, dict) or label not in artifacts:
                    errors.append(f"missing shared artifact: {label}")

        return HandoffValidationResult(
            valid=not errors,
            errors=errors,
            resolved_agent_id=resolved_agent_id,
        )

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
