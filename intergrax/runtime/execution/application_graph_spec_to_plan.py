# © Artur Czarnecki. All rights reserved.

"""Convert a neutral ``ApplicationGraphTopology`` into a Nexus plan (Phase ORCH-2, FLOW-2/14)."""

from __future__ import annotations

from collections import defaultdict
from uuid import uuid4

from intergrax.contracts.application_graph_topology import (
    ApplicationGraphTopology,
    GraphEdgeKind,
)
from intergrax.contracts.delegation_budget_policy import (
    DelegationBudgetPolicy,
    apply_delegation_budget_to_subtask,
)
from intergrax.contracts.subtask_contract import SubtaskContract
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.nexus.task_classifier import TaskClassification
from intergrax.runtime.task.task import Task


def _step_id_for_agent(agent_id: str) -> str:
    return f"node_{agent_id}"


def application_graph_spec_to_nexus_plan(
    spec: ApplicationGraphTopology,
    task: Task,
    *,
    classification: str,
    delegation_budget: DelegationBudgetPolicy | None = None,
) -> NexusPlan:
    """
    Map declarative application topology to a ``NexusPlan``.

    ``DEPENDS_ON`` edges become ``PlanStep.depends_on``.
    ``DELEGATES_TO`` edges expand per ADR-FLOW-001: child step depends on parent;
    ``DelegationSpec`` (via ``SubtaskContract``) is attached on the **child** step.
    """
    if not spec.nodes:
        raise ValueError("ApplicationGraphSpec must contain at least one node")

    depends_on: dict[str, list[str]] = defaultdict(list)
    child_delegations: dict[str, SubtaskContract] = {}

    for edge in spec.edges:
        source_step = _step_id_for_agent(edge.source_agent_id)
        target_step = _step_id_for_agent(edge.target_agent_id)
        if edge.kind is GraphEdgeKind.DEPENDS_ON:
            if source_step not in depends_on[target_step]:
                depends_on[target_step].append(source_step)
        elif edge.kind is GraphEdgeKind.DELEGATES_TO:
            if source_step not in depends_on[target_step]:
                depends_on[target_step].append(source_step)
            contract = SubtaskContract(
                child_agent_id=edge.target_agent_id,
                objective=f"delegated subtask from {edge.source_agent_id}",
                inherit_tool_policy=False,
            )
            if delegation_budget is not None:
                contract = apply_delegation_budget_to_subtask(contract, delegation_budget)
            child_delegations[target_step] = contract

    steps: list[PlanStep] = []
    for node in spec.nodes:
        step_id = _step_id_for_agent(node.agent_id)
        contract = child_delegations.get(step_id)
        delegation = None
        if contract is not None:
            parent_candidates = depends_on.get(step_id, [])
            parent_step_id = parent_candidates[0] if parent_candidates else None
            delegation = contract.to_delegation_spec(parent_node_id=parent_step_id)
        steps.append(
            PlanStep(
                step_id=step_id,
                agent_id=node.agent_id,
                capability=task.context.capability,
                # A declared node states no part of its own: its agent gets the request itself.
                description="",
                depends_on=list(depends_on.get(step_id, [])),
                delegation=delegation,
            )
        )

    criteria = ["non_empty_summary"]
    if task.context.capability:
        criteria.append(f"capability:{task.context.capability}")

    plan_metadata: dict[str, str] = {}
    if spec.evaluator_loop is not None:
        plan_metadata["evaluator_loop.v1"] = spec.evaluator_loop.model_dump_json()

    return NexusPlan(
        plan_id=f"graph_plan_{uuid4().hex}",
        task_id=task.task_id,
        classification=classification or TaskClassification.MULTI_AGENT.value,
        steps=steps,
        validation_criteria=criteria,
        graph_retry_on_error=spec.retry_on_error,
        plan_metadata=plan_metadata,
    )


def _paused_plan_was_seeded_from(task: Task, spec: ApplicationGraphTopology) -> bool:
    """True when the checkpointed plan is the graph-seeded plan of this very topology.

    Requires the paused plan snapshot to carry the same plan id as the task, the ``graph_spec``
    planner source, and exactly the step ids this topology derives.
    """
    orchestration = task.runtime.orchestration
    checkpoint = orchestration.runtime_checkpoint
    if checkpoint is None or checkpoint.plan_snapshot is None:
        return False
    snapshot = checkpoint.plan_snapshot
    if snapshot.get("plan_id") != orchestration.plan_id:
        return False
    metadata = snapshot.get("plan_metadata")
    if not isinstance(metadata, dict) or metadata.get("planner_source") != "graph_spec":
        return False
    steps = snapshot.get("steps")
    if not isinstance(steps, list):
        return False
    paused_step_ids = [step.get("step_id") for step in steps if isinstance(step, dict)]
    expected = [_step_id_for_agent(node.agent_id) for node in spec.nodes]
    return len(paused_step_ids) == len(steps) and paused_step_ids == expected


def should_seed_plan_from_graph_spec(task: Task, spec: ApplicationGraphTopology) -> bool:
    """
    True when the task has no pre-built plan id (or resumes a plan seeded from this topology) and
    capability matches graph seed rules.

    Rules (ORCH-CONFIG.2 / ADR-FLOW-004):
    1. ``trigger_capabilities`` non-empty → capability must be listed explicitly.
    2. ``trigger_capabilities`` empty → capability must end with ``pipeline_capability_suffix``.
    """
    plan_id = task.runtime.orchestration.plan_id
    if plan_id is not None and plan_id.strip():
        # A resumed task carries the paused plan id and its runtime checkpoint. Re-seed only when the
        # paused plan demonstrably came from this topology; a pre-built plan keeps blocking seeding.
        if not _paused_plan_was_seeded_from(task, spec):
            return False
    if not spec.nodes:
        return False

    capability = (task.context.capability or "").strip()
    if not capability:
        return False

    explicit = [item.strip() for item in spec.trigger_capabilities if item.strip()]
    if explicit:
        return capability in explicit

    suffix = spec.pipeline_capability_suffix
    if suffix and capability.endswith(suffix):
        return True
    return False


__all__ = [
    "application_graph_spec_to_nexus_plan",
    "should_seed_plan_from_graph_spec",
]
