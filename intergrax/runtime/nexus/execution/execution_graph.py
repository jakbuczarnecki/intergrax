# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.delegation import DelegationSpec
from intergrax.contracts.orchestration_topology import OrchestrationSlotId


class ExecutionGraphCycleError(ValueError):
    """Raised when the execution graph contains a dependency cycle."""


class ExecutionGraphConstructionError(ValueError):
    """Raised when plan→execution graph conversion cannot satisfy declared metadata."""


class EvaluatorLoopMetadataError(ExecutionGraphConstructionError):
    """evaluator_loop.v1 plan metadata is present but not parseable or schema-valid."""


class EvaluatorLoopProducerNotFoundError(ExecutionGraphConstructionError):
    """evaluator_loop.v1 references a producer agent absent from the generated graph."""


class ExecutionNodeStatus(str, Enum):  # noqa: UP042
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class ExecutionNode(BaseModel):
    """Node in a Nexus execution graph (§24)."""

    node_id: str
    orchestration_slot_id: OrchestrationSlotId | None = None
    agent_id: str | None = None
    capability: str | None = None
    description: str = ""
    depends_on: list[str] = Field(default_factory=list)
    status: ExecutionNodeStatus = ExecutionNodeStatus.PENDING
    batch_index: int = 0
    execution_result: AgentExecutionResult | None = None
    delegation: DelegationSpec | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SupersededNodeResult(BaseModel):
    """A result a plan revision made no longer current, kept as history with its evidence."""

    node_id: str
    plan_revision: int
    execution_result: AgentExecutionResult


class ExecutionGraph(BaseModel):
    """Task execution graph with dependency edges (§24)."""

    graph_id: str
    task_id: str
    nodes: list[ExecutionNode] = Field(default_factory=list)
    # Revision of the accepted plan these nodes come from; ``graph_id`` is the plan id.
    plan_revision: int = 0
    superseded_results: list[SupersededNodeResult] = Field(default_factory=list)

    def node_by_id(self, node_id: str) -> ExecutionNode:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise KeyError(f"ExecutionNode not found: {node_id}")

    def batches(self) -> list[list[ExecutionNode]]:
        """Topological batches: nodes in a batch may run in parallel (§25)."""
        if not self.nodes:
            return []

        node_map = {n.node_id: n for n in self.nodes}
        in_degree: dict[str, int] = {n.node_id: len(n.depends_on) for n in self.nodes}
        batches: list[list[ExecutionNode]] = []
        batch_index = 0

        while in_degree:
            ready_ids = [nid for nid, deg in in_degree.items() if deg == 0]
            if not ready_ids:
                remaining = list(in_degree.keys())
                raise ExecutionGraphCycleError(f"cycle detected in execution graph; remaining nodes: {remaining}")

            batch: list[ExecutionNode] = []
            for nid in ready_ids:
                node = node_map[nid]
                node.batch_index = batch_index
                batch.append(node)
                del in_degree[nid]

            batches.append(batch)
            batch_index += 1

            for completed_id in ready_ids:
                for nid in list(in_degree.keys()):
                    if completed_id in node_map[nid].depends_on:
                        in_degree[nid] -= 1

        return batches
