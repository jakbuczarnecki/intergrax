# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr

from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.delegation import DelegationSpec
from intergrax.contracts.orchestration_topology import OrchestrationSlotId

# Why a pending node cannot start: {"reason": ..., "blocking_node_id": ...}. Derived on every
# scheduling round, so it follows the current graph.
NODE_BLOCKED_METADATA_KEY = "blocked"
GOVERNANCE_PAUSE_NODE_KEY = "governance_pause"
BLOCKED_BY_FAILED_DEPENDENCY = "dependency_failed"
BLOCKED_BY_PAUSED_DEPENDENCY = "dependency_paused"
BLOCKED_BY_UNFINISHED_DEPENDENCY = "dependency_unfinished"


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

    @property
    def has_current_result(self) -> bool:
        """Completed, or restored from a checkpoint: dependents may start."""
        if self.status is ExecutionNodeStatus.COMPLETED:
            return True
        return (
            self.status is ExecutionNodeStatus.SKIPPED
            and self.execution_result is not None
            and not self.metadata.get("cancelled")
        )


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
    # Nodes this instance ran to a result or a pause. Never serialized: a resumed run starts empty.
    _held_node_ids: set[str] = PrivateAttr(default_factory=set)
    _retained_results: dict[str, AgentExecutionResult] = PrivateAttr(default_factory=dict)

    def hold(self, node_id: str) -> None:
        """Remember that ``node_id`` ran in this instance."""
        self._held_node_ids.add(node_id)

    def retain_result(self, node_id: str, result: AgentExecutionResult) -> None:
        """Keep a completed result that a run-level retry would otherwise drop."""
        self._retained_results[node_id] = result

    def retained_result(self, node_id: str) -> AgentExecutionResult | None:
        return self._retained_results.get(node_id)

    def holds(self, node: ExecutionNode) -> bool:
        """True while the node's run here stands (current result or pause) and must not repeat."""
        if node.node_id not in self._held_node_ids or node.execution_result is None:
            return False
        if node.has_current_result:
            return True
        return (
            node.status is ExecutionNodeStatus.PENDING
            and node.execution_result.status is AgentExecutionStatus.NEEDS_INPUT
        )

    def node_by_id(self, node_id: str) -> ExecutionNode:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise KeyError(f"ExecutionNode not found: {node_id}")

    def mark_blocked(self, node: ExecutionNode) -> bool:
        """
        Record on ``node`` why it cannot start, or clear the record; return whether it is blocked.

        A block passes down the graph unchanged, so ``blocking_node_id`` names the node that
        failed or paused. Dependencies must have been marked first (batch order).
        """
        for dependency_id in node.depends_on:
            dependency = self.node_by_id(dependency_id)
            if dependency.has_current_result:
                continue
            inherited = dependency.metadata.get(NODE_BLOCKED_METADATA_KEY)
            if dependency.status is ExecutionNodeStatus.FAILED:
                block = {"reason": BLOCKED_BY_FAILED_DEPENDENCY, "blocking_node_id": dependency_id}
            elif dependency.metadata.get(GOVERNANCE_PAUSE_NODE_KEY):
                block = {"reason": BLOCKED_BY_PAUSED_DEPENDENCY, "blocking_node_id": dependency_id}
            elif isinstance(inherited, dict):
                block = dict(inherited)
            else:
                block = {"reason": BLOCKED_BY_UNFINISHED_DEPENDENCY, "blocking_node_id": dependency_id}
            node.metadata[NODE_BLOCKED_METADATA_KEY] = block
            return True
        node.metadata.pop(NODE_BLOCKED_METADATA_KEY, None)
        return False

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
