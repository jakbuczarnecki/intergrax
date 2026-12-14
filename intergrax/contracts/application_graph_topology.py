# © Artur Czarnecki. All rights reserved.

"""Neutral application graph topology (Tier-0 contract; Tier-3 ``ApplicationGraphSpec`` subclasses it)."""

from __future__ import annotations

from enum import Enum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from intergrax.contracts.evaluator_loop import EvaluatorLoopGraphBinding


class GraphEdgeKind(str, Enum):  # noqa: UP042
    DEPENDS_ON = "depends_on"
    DELEGATES_TO = "delegates_to"


class GraphEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_agent_id: str
    target_agent_id: str
    kind: GraphEdgeKind = GraphEdgeKind.DEPENDS_ON


class GraphNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_id: str
    contract_id: str | None = None


class CodeCraftGraphBinding(BaseModel):
    """Optional code craft node in application graph specs (ECC-5)."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str
    goal_template: str = "Synthesize helper for task"
    max_iterations: int = Field(default=8, ge=1, le=64)
    promote_on_success: bool = True


class ApplicationGraphTopology(BaseModel):
    """Declarative multi-agent topology consumed by Tier-1 planning and classification."""

    model_config = ConfigDict(extra="forbid")

    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    retry_on_error: int | None = Field(default=None, ge=0, le=32)
    trigger_capabilities: list[str] = Field(
        default_factory=list,
        description=(
            "When non-empty, graph seeding applies only for these task capabilities. "
            "When empty, seeding uses pipeline_capability_suffix convention (ORCH-CONFIG.2)."
        ),
    )
    pipeline_capability_suffix: str = Field(
        default=".pipeline",
        min_length=1,
        description="Capability suffix that triggers graph seed when trigger_capabilities is empty.",
    )
    evaluator_loop: EvaluatorLoopGraphBinding | None = None
    codecraft_node: CodeCraftGraphBinding | None = None
    capability_nodes: dict[str, list[str]] = Field(
        default_factory=dict,
        description=(
            "Optional per trigger capability: the subset of node agent ids that capability runs. "
            "A capability without an entry runs the whole topology (see effective_topology_for_capability)."
        ),
    )

    def roster_agent_ids(self) -> frozenset[str]:
        return frozenset(node.agent_id for node in self.nodes)

    @model_validator(mode="after")
    def _unique_nodes(self) -> ApplicationGraphTopology:
        seen: set[str] = set()
        for node in self.nodes:
            if node.agent_id in seen:
                raise ValueError(f"duplicate graph node agent_id: {node.agent_id!r}")
            seen.add(node.agent_id)
        return self

    @model_validator(mode="after")
    def _valid_capability_nodes(self) -> ApplicationGraphTopology:
        node_ids = self.roster_agent_ids()
        triggers = {item.strip() for item in self.trigger_capabilities if item.strip()}
        for capability, agent_ids in self.capability_nodes.items():
            if capability not in triggers:
                raise ValueError(f"capability_nodes capability {capability!r} is not a trigger capability")
            if not agent_ids:
                raise ValueError(f"capability_nodes entry {capability!r} must name at least one node")
            if len(set(agent_ids)) != len(agent_ids):
                raise ValueError(f"capability_nodes entry {capability!r} has duplicate node ids")
            unknown = [agent_id for agent_id in agent_ids if agent_id not in node_ids]
            if unknown:
                raise ValueError(f"capability_nodes entry {capability!r} names unknown nodes: {unknown}")
        return self


def effective_topology_for_capability(
    topology: ApplicationGraphTopology,
    capability: str | None,
) -> ApplicationGraphTopology:
    """The topology a task of ``capability`` runs: the same object when no entry exists.

    Otherwise only the named nodes and the edges with both ends inside. A dropped ``DELEGATES_TO`` edge
    into a kept node fails closed (its delegation contract would silently vanish).
    """
    key = (capability or "").strip()
    agent_ids = topology.capability_nodes.get(key) if key else None
    if not agent_ids:
        return topology
    kept = set(agent_ids)
    for edge in topology.edges:
        if (
            edge.kind is GraphEdgeKind.DELEGATES_TO
            and edge.target_agent_id in kept
            and edge.source_agent_id not in kept
        ):
            raise ValueError(
                f"capability {key!r} drops delegating node {edge.source_agent_id!r} "
                f"of kept node {edge.target_agent_id!r}"
            )
    loop = topology.evaluator_loop
    loop_ids = {loop.producer_agent_id, loop.evaluator_agent_id, loop.revise_agent_id} if loop is not None else set()
    craft = topology.codecraft_node
    return topology.model_copy(
        update={
            "nodes": [node for node in topology.nodes if node.agent_id in kept],
            "edges": [e for e in topology.edges if e.source_agent_id in kept and e.target_agent_id in kept],
            "evaluator_loop": loop if loop is not None and loop_ids <= kept else None,
            "codecraft_node": craft if craft is not None and craft.agent_id in kept else None,
            "capability_nodes": {},
        }
    )


@runtime_checkable
class HostGraphTopologySource(Protocol):
    """Live read access to the current graph topology (planner reads it at plan time)."""

    def current_graph_topology(self) -> ApplicationGraphTopology | None: ...


__all__ = [
    "ApplicationGraphTopology",
    "CodeCraftGraphBinding",
    "GraphEdge",
    "GraphEdgeKind",
    "GraphNode",
    "HostGraphTopologySource",
    "effective_topology_for_capability",
]
