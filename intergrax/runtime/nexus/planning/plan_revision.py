# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Versioned revision of an accepted Nexus plan on a live execution graph (IIS-W3-04).

There is one accepted plan per run. It travels with the task as :class:`PlanRevisionContext`;
the execution graph carries the same revision number. A revision applies only against that exact
parent and is applied whole or not at all.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from intergrax.contracts.accepted_goal import AcceptedGoal, accepted_goal_from_wire
from intergrax.contracts.agent_decision import PlanDelta
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
    SupersededNodeResult,
)
from intergrax.runtime.nexus.planning.plan_validator import validate_nexus_plan
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead

PLAN_REVISION_CONTEXT_METADATA_KEY = "plan_revision_context"

REFUSAL_NO_ACCEPTED_PLAN = "no_accepted_plan"
REFUSAL_STALE_REVISION = "stale_revision"
REFUSAL_STALE_GOAL = "stale_goal"
REFUSAL_INVALID_CHANGE = "invalid_change"
REFUSAL_PERMISSION_WIDENING = "permission_widening"
REFUSAL_PLAN_INVALID = "plan_invalid"
REFUSAL_ACTIVE_NODE = "active_node"
REFUSAL_UNSETTLED_EFFECT = "unsettled_effect"
REFUSAL_UNPROVEN_ASSUMPTION = "unproven_assumption"
REFUSAL_NOT_AUTHORIZED = "not_authorized"
REFUSAL_REPLAN_BUDGET = "replan_budget_exhausted"
REFUSAL_EQUIVALENT_STRATEGY = "equivalent_strategy"

# Accepted plan metadata: JSON object, assumption id ->
# {"statement": str, "step_ids": [steps that rest on it], "check_step_id": step that tests it}.
DESIGN_ASSUMPTIONS_PLAN_METADATA_KEY = "design_assumptions.v1"
# Task input on resume: a ``FailedAssumption`` claim. Proven only by the recorded execution it names.
FAILED_ASSUMPTION_METADATA_KEY = "failed_assumption.v1"
# What was done with the claim: a ``PlanRevisionRecord``.
ASSUMPTION_REVISION_METADATA_KEY = "assumption_revision.v1"

# Step fields whose change makes a finished result of the step no longer current.
_EXECUTION_FIELDS = {
    "agent_id",
    "capability",
    "description",
    "depends_on",
    "delegation",
    "inputs",
    "outputs",
    "expected_evidence",
}
# Node markers that belong to one execution of a definition, not to the definition.
_RUN_MARKERS = ("cancelled", "node_validation_errors", "handoff_validation_errors", "critic_feedback")
_PAUSE_MARKER = "governance_pause"
# Node metadata: the node left the pass by an error, so what its tools did was never reported.
UNKNOWN_EFFECT_NODE_KEY = "unknown_tool_effect"


@dataclass(frozen=True, slots=True)
class PlanRevisionContext:
    """The accepted plan of a run and the facts its admission used."""

    plan: NexusPlan
    goal: AcceptedGoal | None = None
    requested_capability: str | None = None
    production_mode: bool = False

    def to_metadata(self) -> dict[str, object]:
        return {
            "plan": self.plan.model_dump(mode="json"),
            "goal": None if self.goal is None else dict(self.goal.to_wire()),
            "requested_capability": self.requested_capability,
            "production_mode": self.production_mode,
        }

    @classmethod
    def from_metadata(cls, value: object) -> PlanRevisionContext | None:
        if not isinstance(value, dict):
            return None
        goal = value.get("goal")
        capability = value.get("requested_capability")
        return cls(
            plan=NexusPlan.model_validate(value["plan"]),
            goal=None if goal is None else accepted_goal_from_wire(goal),
            requested_capability=None if capability is None else str(capability),
            production_mode=bool(value.get("production_mode")),
        )


class FailedAssumption(BaseModel):
    """A design assumption of one accepted plan revision, with the execution that disproved it."""

    model_config = ConfigDict(extra="forbid")

    assumption_id: str = Field(min_length=1)
    parent_plan_id: str
    parent_revision: int = Field(ge=0)
    goal_revision: int | None = None
    evidence_execution_id: str = Field(min_length=1)
    # Taken from the accepted plan, never from the claimant.
    statement: str = ""
    check_step_id: str = ""
    step_ids: list[str] = Field(default_factory=list)


class PlanRevisionRecord(BaseModel):
    """What one revision request asked for and what was done with it."""

    plan_id: str
    parent_revision: int | None
    revision: int | None = None
    requested_by: str
    reason: str
    goal_revision: int | None = None
    failed_assumption: FailedAssumption | None = None
    applied: bool = False
    refusals: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    added: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    changed: list[str] = Field(default_factory=list)
    dependency_changes: list[str] = Field(default_factory=list)
    invalidated: list[str] = Field(default_factory=list)
    preserved: list[str] = Field(default_factory=list)
    topology_before: list[str] = Field(default_factory=list)
    topology_after: list[str] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class PlanRevisionApplication:
    record: PlanRevisionRecord
    # Results that stopped being current; the caller drops them from its working outputs.
    superseded: tuple[AgentExecutionResult, ...] = ()
    # Every node that has to run again, with or without an earlier result.
    affected: frozenset[str] = frozenset()


class _Refusal(Exception):
    def __init__(self, code: str, errors: list[str]) -> None:
        super().__init__(code)
        self.code = code
        self.errors = errors


def _topology(graph: ExecutionGraph) -> list[str]:
    return [f"{node.node_id}<-{','.join(node.depends_on)}" for node in graph.nodes]


def _parse_steps(raw_steps: list[object]) -> list[PlanStep]:
    steps: list[PlanStep] = []
    for raw in raw_steps:
        if not isinstance(raw, dict):
            raise _Refusal(REFUSAL_INVALID_CHANGE, ["a step must be an object"])
        unknown = sorted(str(key) for key in raw if key not in PlanStep.model_fields)
        if unknown:
            raise _Refusal(REFUSAL_INVALID_CHANGE, [f"unknown step fields: {unknown}"])
        try:
            steps.append(PlanStep.model_validate(raw))
        except ValidationError as exc:
            raise _Refusal(REFUSAL_INVALID_CHANGE, [str(exc)]) from exc
    return steps


def _revised_steps(plan: NexusPlan, graph: ExecutionGraph, delta: PlanDelta) -> list[PlanStep]:
    current = {step.step_id: step for step in plan.steps}
    removed = set(delta.remove_node_ids)
    replaced = _parse_steps(list(delta.replace_nodes))
    added = _parse_steps(list(delta.add_nodes))
    replacements = {step.step_id: step for step in replaced}
    errors: list[str] = []
    if not (removed or replaced or added):
        errors.append("the revision changes nothing")
    if len(replacements) != len(replaced):
        errors.append("a step is replaced more than once")
    errors.extend(f"cannot remove unknown step {step_id!r}" for step_id in sorted(removed - set(current)))
    errors.extend(f"cannot replace unknown step {step_id!r}" for step_id in sorted(set(replacements) - set(current)))
    errors.extend(f"step {step_id!r} is both removed and replaced" for step_id in sorted(removed & set(replacements)))
    taken = set(current) | {node.node_id for node in graph.nodes}
    for step in added:
        if step.step_id in taken:
            errors.append(f"added step id {step.step_id!r} is already used in this run")
        taken.add(step.step_id)
    if errors:
        raise _Refusal(REFUSAL_INVALID_CHANGE, errors)
    steps = [replacements.get(step.step_id, step) for step in plan.steps if step.step_id not in removed]
    steps.extend(added)
    if not steps:
        raise _Refusal(REFUSAL_INVALID_CHANGE, ["the revision removes every step"])
    return steps


def _require_no_widening(plan: NexusPlan, steps: list[PlanStep]) -> None:
    """A revision cannot add, drop or edit a delegation: nothing re-admits that authority here."""
    before = {step.step_id: step for step in plan.steps}
    errors: list[str] = []
    for step in steps:
        parent = before.get(step.step_id)
        parent_delegation = None if parent is None else parent.delegation
        if step.delegation != parent_delegation:
            errors.append(f"step {step.step_id!r}: delegation differs from the parent revision")
        elif parent is not None and parent_delegation is not None and step.agent_id != parent.agent_id:
            errors.append(f"step {step.step_id!r}: the agent of a delegated step cannot change")
    if errors:
        raise _Refusal(REFUSAL_PERMISSION_WIDENING, errors)


def _affected_ids(graph: ExecutionGraph, steps: list[PlanStep], seeds: set[str]) -> set[str]:
    """``seeds`` and everything that depends on them, in the old or the new topology."""
    dependents: dict[str, set[str]] = {}
    edges = [(node.node_id, node.depends_on) for node in graph.nodes]
    edges += [(step.step_id, step.depends_on) for step in steps]
    for node_id, depends_on in edges:
        for dep in depends_on:
            dependents.setdefault(dep, set()).add(node_id)
    affected = set(seeds)
    frontier = list(seeds)
    while frontier:
        for node_id in dependents.get(frontier.pop(), ()):
            if node_id not in affected:
                affected.add(node_id)
                frontier.append(node_id)
    return affected


def _require_settled(graph: ExecutionGraph, affected: set[str]) -> None:
    """
    Never overwrite a node that is running or paused, or one whose tool effect has no settled outcome.

    The graph holds no typed unknown-effect fact, so a failed or partial execution that used tools
    is treated as unsettled.
    """
    nodes = [node for node in graph.nodes if node.node_id in affected]
    active = [
        node.node_id for node in nodes if node.status is ExecutionNodeStatus.RUNNING or node.metadata.get(_PAUSE_MARKER)
    ]
    if active:
        raise _Refusal(REFUSAL_ACTIVE_NODE, [f"node {node_id!r} is not settled" for node_id in active])
    unsettled = [
        node.node_id
        for node in nodes
        if node.execution_result is not None
        and (node.execution_result.used_tools or node.metadata.get(UNKNOWN_EFFECT_NODE_KEY))
        and (node.status is ExecutionNodeStatus.FAILED or node.execution_result.status is AgentExecutionStatus.PARTIAL)
    ]
    if unsettled:
        raise _Refusal(
            REFUSAL_UNSETTLED_EFFECT,
            [f"node {node_id!r} has a tool effect without a settled outcome" for node_id in unsettled],
        )


def _node_from_step(step: PlanStep, node: ExecutionNode | None) -> ExecutionNode:
    if node is None:
        return ExecutionNode(
            node_id=step.step_id,
            agent_id=step.agent_id,
            capability=step.capability,
            description=step.description,
            depends_on=list(step.depends_on),
            delegation=step.delegation,
        )
    node.agent_id = step.agent_id
    node.capability = step.capability
    node.description = step.description
    node.depends_on = list(step.depends_on)
    node.delegation = step.delegation
    node.status = ExecutionNodeStatus.PENDING
    node.execution_result = None
    for marker in _RUN_MARKERS:
        node.metadata.pop(marker, None)
    return node


def apply_plan_revision(
    graph: ExecutionGraph,
    context: PlanRevisionContext | None,
    delta: PlanDelta,
    *,
    registry: AgentRegistryRead,
    requested_by: str,
    remaining_budget: RunBudget | None = None,
    failed_assumption: FailedAssumption | None = None,
) -> tuple[PlanRevisionApplication, PlanRevisionContext | None]:
    """
    Admit ``delta`` against the accepted plan and apply it to ``graph``.

    Synchronous on purpose: there is no await between the parent check and the change, so two
    requests against the same parent cannot both apply. A refused request changes nothing. The
    second value is the newly accepted context, or ``None`` when refused.
    """
    record = PlanRevisionRecord(
        plan_id=delta.parent_plan_id or graph.graph_id,
        parent_revision=delta.parent_revision,
        requested_by=requested_by or delta.requested_by,
        reason=delta.description,
        goal_revision=delta.goal_revision,
        failed_assumption=failed_assumption,
        topology_before=_topology(graph),
    )
    record.topology_after = list(record.topology_before)
    try:
        if context is None:
            raise _Refusal(REFUSAL_NO_ACCEPTED_PLAN, ["the run carries no accepted plan"])
        plan = context.plan
        if (
            delta.parent_plan_id != plan.plan_id
            or graph.graph_id != plan.plan_id
            or delta.parent_revision != plan.revision
            or graph.plan_revision != plan.revision
        ):
            raise _Refusal(
                REFUSAL_STALE_REVISION,
                [f"accepted plan is {plan.plan_id!r} revision {plan.revision}"],
            )
        goal = context.goal
        if delta.goal_revision is not None and (goal is None or goal.revision != delta.goal_revision):
            raise _Refusal(REFUSAL_STALE_GOAL, ["the request names a goal revision that is not the accepted one"])
        record.goal_revision = None if goal is None else goal.revision

        steps = _revised_steps(plan, graph, delta)
        _require_no_widening(plan, steps)

        before = {step.step_id: step for step in plan.steps}
        after = {step.step_id: step for step in steps}
        record.added = [step_id for step_id in after if step_id not in before]
        record.removed = [step_id for step_id in before if step_id not in after]
        record.changed = [
            step_id
            for step_id, step in after.items()
            if step_id in before
            and step.model_dump(include=_EXECUTION_FIELDS) != before[step_id].model_dump(include=_EXECUTION_FIELDS)
        ]
        record.dependency_changes = [
            f"{step_id}: {','.join(before[step_id].depends_on)} -> {','.join(after[step_id].depends_on)}"
            for step_id in record.changed
            if before[step_id].depends_on != after[step_id].depends_on
        ]
        # Work resting on a failed assumption runs again even when its definition is unchanged.
        disproved: set[str] = set()
        if failed_assumption is not None:
            disproved = {*failed_assumption.step_ids, failed_assumption.check_step_id} & set(before)
        affected = _affected_ids(graph, steps, {*record.changed, *record.removed, *disproved})
        completed = {node.node_id for node in graph.nodes if node.status is ExecutionNodeStatus.COMPLETED}

        candidate = plan.model_copy(
            update={
                "steps": steps,
                "revision": plan.revision + 1,
                # An agent proposed these steps, so they are admitted by the model-plan checks.
                "plan_metadata": {**plan.plan_metadata, "proposed_steps": str(len(steps)), "used_fallback": "false"},
            },
        )
        # Work that stays done is not charged again against the remaining budget.
        spent = completed - affected
        admitted_view = candidate.model_copy(
            update={
                "steps": [
                    step.model_copy(update={"estimate": None}) if step.step_id in spent else step for step in steps
                ],
            },
        )
        errors = validate_nexus_plan(
            admitted_view,
            registry,
            production_mode=context.production_mode,
            requested_capability=context.requested_capability,
            goal=goal,
            remaining_budget=remaining_budget,
        )
        if errors:
            raise _Refusal(REFUSAL_PLAN_INVALID, errors)
        _require_settled(graph, affected)
    except _Refusal as refusal:
        record.refusals = [refusal.code]
        record.errors = refusal.errors
        return PlanRevisionApplication(record=record), None

    nodes = {node.node_id: node for node in graph.nodes}
    superseded: list[AgentExecutionResult] = []
    for node in graph.nodes:
        if node.node_id in affected and node.execution_result is not None:
            record.invalidated.append(node.node_id)
            superseded.append(node.execution_result)
            graph.superseded_results.append(
                SupersededNodeResult(
                    node_id=node.node_id,
                    plan_revision=plan.revision,
                    execution_result=node.execution_result,
                ),
            )
    revised: list[ExecutionNode] = []
    for step in steps:
        node = nodes.get(step.step_id)
        if node is not None and step.step_id not in affected:
            revised.append(node)
        else:
            revised.append(_node_from_step(step, node))
    # Nodes added at run time (handoffs) stay only while nothing they depend on changed.
    revised.extend(node for node in graph.nodes if node.node_id not in before and node.node_id not in affected)
    graph.nodes = revised
    graph.plan_revision = candidate.revision

    record.applied = True
    record.revision = candidate.revision
    record.preserved = [node.node_id for node in revised if node.node_id in completed - affected]
    record.topology_after = _topology(graph)
    accepted = PlanRevisionContext(
        plan=candidate,
        goal=goal,
        requested_capability=context.requested_capability,
        production_mode=context.production_mode,
    )
    return PlanRevisionApplication(record=record, superseded=tuple(superseded), affected=frozenset(affected)), accepted
