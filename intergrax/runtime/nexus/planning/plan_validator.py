# © Artur Czarnecki. All rights reserved.

"""Nexus plan structural validation (COG-1.3 / ORCH-CONFIG.10)."""

from __future__ import annotations

from intergrax.contracts.accepted_goal import AcceptedGoal
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead

# Stable codes that end the graph and field errors, so a repair or a comparison can group them.
PLAN_ERROR_MISSING_STEP_ID = "missing_step_id"
PLAN_ERROR_DUPLICATE_STEP = "duplicate_step"
PLAN_ERROR_DUPLICATE_DEPENDENCY = "duplicate_dependency"
PLAN_ERROR_DEPENDENCY_CYCLE = "dependency_cycle"
PLAN_ERROR_UNKNOWN_CAPABILITY = "unknown_capability"
PLAN_ERROR_MISSING_CAPABILITY = "missing_capability"
PLAN_ERROR_UNPRODUCED_INPUT = "unproduced_input"
PLAN_ERROR_UNKNOWN_CRITERION = "unknown_criterion"
PLAN_ERROR_UNCOVERED_CRITERION = "uncovered_criterion"
PLAN_ERROR_UNJUSTIFIED_STEP = "unjustified_step"
PLAN_ERROR_ESTIMATE_OVER_BUDGET = "estimate_over_budget"
PLAN_ERROR_ALTERNATIVE_GROUP_NAME = "alternative_group_name"
PLAN_ERROR_ALTERNATIVE_GROUP_SIZE = "alternative_group_size"
PLAN_ERROR_ALTERNATIVE_GROUP_COUNT = "alternative_group_count"
PLAN_ERROR_ALTERNATIVE_GROUP_DEPENDENCY = "alternative_group_dependency"
PLAN_ERROR_ALTERNATIVE_GROUP_CRITERIA = "alternative_group_criteria"
PLAN_ERROR_ALTERNATIVE_GROUP_CONSUMED = "alternative_group_consumed"

# Alternatives repeat work; their estimates count against the plan budget like any step.
MAX_ALTERNATIVE_GROUP_SIZE = 5


def validate_nexus_plan(
    plan: NexusPlan,
    registry: AgentRegistryRead,
    *,
    production_mode: bool = False,
    requested_capability: str | None = None,
    goal: AcceptedGoal | None = None,
    remaining_budget: RunBudget | None = None,
) -> list[str]:
    """
    Return human-readable validation errors for ``plan``.

    Checks the step graph (blank or duplicate step ids, unknown or repeated ``depends_on`` references,
    cycles) and unregistered ``agent_id`` values. With
    ``production_mode`` it also refuses a step naming an agent the production router would refuse
    (registered, not routable) and a step without an agent when nothing routable could serve it.

    In both modes it refuses a step input no step it depends on produces and, when
    ``remaining_budget`` is given, step estimates above it. With ``goal`` it refuses unknown and
    uncovered mandatory criteria. A plan proposed by a model is also refused for a capability no
    routable agent declares (other than ``requested_capability``), for a step with neither agent
    nor capability and, with ``goal``, for a step that contributes to nothing.
    """
    if not plan.steps:
        return []

    errors: list[str] = _graph_errors(plan)
    step_ids = {step.step_id for step in plan.steps}
    known_agents = set(registry.list_agent_ids())

    for step in plan.steps:
        for dep in step.depends_on:
            if dep not in step_ids:
                errors.append(f"step {step.step_id!r}: unknown depends_on {dep!r}")
        if step.agent_id and step.agent_id not in known_agents:
            errors.append(f"step {step.step_id!r}: unknown agent_id {step.agent_id!r}")
        elif production_mode:
            errors.extend(_production_step_errors(step, registry))

    errors.extend(_input_errors(plan))
    errors.extend(_alternative_group_errors(plan))
    if _is_model_plan(plan):
        errors.extend(
            _capability_errors(
                plan,
                registry,
                production_mode=production_mode,
                requested_capability=requested_capability,
            ),
        )
    if goal is not None:
        errors.extend(_criteria_errors(plan, goal))
    if remaining_budget is not None:
        errors.extend(_budget_errors(plan, remaining_budget))
    return errors


def _is_model_plan(plan: NexusPlan) -> bool:
    """A model's proposal admitted as the plan, not a deterministic, seeded or fallback plan."""
    metadata = plan.plan_metadata
    return "proposed_steps" in metadata and metadata.get("used_fallback") != "true"


def _input_errors(plan: NexusPlan) -> list[str]:
    by_id = {step.step_id: step for step in plan.steps}
    errors: list[str] = []
    for step in plan.steps:
        if not step.inputs:
            continue
        ancestors: set[str] = set()
        frontier = list(step.depends_on)
        while frontier:
            step_id = frontier.pop()
            if step_id in by_id and step_id not in ancestors:
                ancestors.add(step_id)
                frontier.extend(by_id[step_id].depends_on)
        produced = {name for step_id in ancestors - {step.step_id} for name in by_id[step_id].outputs}
        errors.extend(
            f"step {step.step_id!r}: input {name!r} is not an output of any step it depends on "
            f"[{PLAN_ERROR_UNPRODUCED_INPUT}]"
            for name in step.inputs
            if name not in produced
        )
    return errors


def _capability_errors(
    plan: NexusPlan,
    registry: AgentRegistryRead,
    *,
    production_mode: bool,
    requested_capability: str | None,
) -> list[str]:
    errors: list[str] = []
    for step in plan.steps:
        if not step.capability:
            if not step.agent_id:
                errors.append(
                    f"step {step.step_id!r}: needs an agent_id or a capability [{PLAN_ERROR_MISSING_CAPABILITY}]",
                )
            continue
        # The task's own capability is not an invention, and production already reports agentless steps.
        if step.capability == requested_capability or (production_mode and not step.agent_id):
            continue
        if not registry.find_by_capability(step.capability, production_mode=production_mode):
            errors.append(
                f"step {step.step_id!r}: no routable agent declares capability {step.capability!r} "
                f"[{PLAN_ERROR_UNKNOWN_CAPABILITY}]",
            )
    return errors


def _alternative_group_errors(plan: NexusPlan) -> list[str]:
    """
    Rules of ``PlanStep.alternative_group``.

    One group per plan, and no step may depend on a member: disagreement is resolved after the
    graph ran, so nothing may have consumed an unresolved answer before that.
    """
    groups: dict[str, list[PlanStep]] = {}
    for step in plan.steps:
        if step.alternative_group is not None:
            groups.setdefault(step.alternative_group, []).append(step)
    if not groups:
        return []
    errors: list[str] = []
    if len(groups) > 1:
        errors.append(
            f"plan declares {len(groups)} alternative groups, one is allowed [{PLAN_ERROR_ALTERNATIVE_GROUP_COUNT}]"
        )
    by_id = {step.step_id: step for step in plan.steps}
    for name, members in groups.items():
        label = f"alternative group {name!r}"
        if not name.strip():
            errors.append(f"{label}: name is blank [{PLAN_ERROR_ALTERNATIVE_GROUP_NAME}]")
        if not 2 <= len(members) <= MAX_ALTERNATIVE_GROUP_SIZE:
            errors.append(
                f"{label}: {len(members)} steps, needs 2 to {MAX_ALTERNATIVE_GROUP_SIZE} "
                f"[{PLAN_ERROR_ALTERNATIVE_GROUP_SIZE}]",
            )
        if len({frozenset(step.covers_criteria) for step in members}) > 1:
            errors.append(f"{label}: steps cover different criteria [{PLAN_ERROR_ALTERNATIVE_GROUP_CRITERIA}]")
        member_ids = {step.step_id for step in members}
        for step in members:
            ancestors: set[str] = set()
            frontier = list(step.depends_on)
            while frontier:
                step_id = frontier.pop()
                if step_id in by_id and step_id not in ancestors:
                    ancestors.add(step_id)
                    frontier.extend(by_id[step_id].depends_on)
            if ancestors & member_ids:
                errors.append(
                    f"step {step.step_id!r}: depends on a step of its own {label} "
                    f"[{PLAN_ERROR_ALTERNATIVE_GROUP_DEPENDENCY}]",
                )
        errors.extend(
            f"step {step.step_id!r}: depends on {label}, which no step may consume "
            f"[{PLAN_ERROR_ALTERNATIVE_GROUP_CONSUMED}]"
            for step in plan.steps
            if step.step_id not in member_ids and member_ids & set(step.depends_on)
        )
    return errors


def _criteria_errors(plan: NexusPlan, goal: AcceptedGoal) -> list[str]:
    known = {criterion.criterion_id for criterion in goal.success_criteria}
    errors = [
        f"step {step.step_id!r}: criterion {criterion_id!r} is not in the accepted goal "
        f"[{PLAN_ERROR_UNKNOWN_CRITERION}]"
        for step in plan.steps
        for criterion_id in step.covers_criteria
        if criterion_id not in known
    ]
    model_plan = _is_model_plan(plan)
    # One step that was not decomposed by a model carries the whole objective.
    whole_objective = len(plan.steps) == 1 and not plan.steps[0].covers_criteria and not model_plan
    if not whole_objective:
        covered = {criterion_id for step in plan.steps for criterion_id in step.covers_criteria}
        errors.extend(
            f"mandatory criterion {criterion.criterion_id!r}: no step covers it [{PLAN_ERROR_UNCOVERED_CRITERION}]"
            for criterion in goal.success_criteria
            if criterion.mandatory and criterion.criterion_id not in covered
        )
    if model_plan and len(plan.steps) > 1:
        used = {dep for step in plan.steps for dep in step.depends_on}
        errors.extend(
            f"step {step.step_id!r}: covers no criterion and no step depends on it [{PLAN_ERROR_UNJUSTIFIED_STEP}]"
            for step in plan.steps
            if not step.covers_criteria and step.step_id not in used
        )
    return errors


def _budget_errors(plan: NexusPlan, remaining: RunBudget) -> list[str]:
    estimates = [step.estimate for step in plan.steps if step.estimate is not None]
    if not estimates:
        return []
    totals = (
        ("llm_calls", sum(item.llm_calls or 0 for item in estimates), remaining.max_llm_calls),
        ("tool_calls", sum(item.tool_calls or 0 for item in estimates), remaining.max_tool_calls),
        ("total_tokens", sum(item.total_tokens or 0 for item in estimates), remaining.max_total_tokens),
        ("wall_time_seconds", _longest_chain_seconds(plan), remaining.max_wall_time_seconds),
    )
    return [
        f"plan estimate of {name} {total} is above the remaining run budget {limit} [{PLAN_ERROR_ESTIMATE_OVER_BUDGET}]"
        for name, total, limit in totals
        if limit is not None and total > limit
    ]


def _longest_chain_seconds(plan: NexusPlan) -> float:
    """Estimated wall time of the slowest dependency chain; steps in a cycle are reported elsewhere."""
    seconds = {step.step_id: (step.estimate.wall_time_seconds or 0.0) if step.estimate else 0.0 for step in plan.steps}
    deps = {step.step_id: set(step.depends_on) & set(seconds) for step in plan.steps}
    finish: dict[str, float] = {}
    while ready := [step_id for step_id in deps if step_id not in finish and deps[step_id] <= set(finish)]:
        for step_id in ready:
            finish[step_id] = seconds[step_id] + max((finish[dep] for dep in deps[step_id]), default=0.0)
    return max(finish.values(), default=0.0)


def _graph_errors(plan: NexusPlan) -> list[str]:
    """Defects that make the execution graph fail or silently drop a step."""
    errors: list[str] = []
    seen: set[str] = set()
    for position, step in enumerate(plan.steps, start=1):
        if not step.step_id.strip():
            errors.append(f"step number {position}: blank step_id [{PLAN_ERROR_MISSING_STEP_ID}]")
        elif step.step_id in seen:
            errors.append(f"step {step.step_id!r}: step_id is used more than once [{PLAN_ERROR_DUPLICATE_STEP}]")
        seen.add(step.step_id)
        for dep in sorted({dep for dep in step.depends_on if step.depends_on.count(dep) > 1}):
            errors.append(
                f"step {step.step_id!r}: depends_on {dep!r} is listed more than once "
                f"[{PLAN_ERROR_DUPLICATE_DEPENDENCY}]",
            )

    # Unknown references are reported separately, so only known ones can keep a step blocked.
    pending = {step.step_id: set(step.depends_on) & seen for step in plan.steps}
    while ready := {step_id for step_id, deps in pending.items() if not deps}:
        pending = {step_id: deps - ready for step_id, deps in pending.items() if step_id not in ready}
    if pending:
        errors.append(
            f"steps {sorted(pending)}: form or depend on a dependency cycle and can never run "
            f"[{PLAN_ERROR_DEPENDENCY_CYCLE}]",
        )
    return errors


def _production_step_errors(step: PlanStep, registry: AgentRegistryRead) -> list[str]:
    if step.agent_id:
        if registry.is_routable(step.agent_id, production_mode=True):
            return []
        return [
            f"step {step.step_id!r}: agent_id {step.agent_id!r} is registered but not routable in production",
        ]
    if step.capability:
        if registry.find_by_capability(step.capability, production_mode=True):
            return []
        return [
            f"step {step.step_id!r}: no agent without agent_id is routable in production "
            f"for capability {step.capability!r}",
        ]
    if registry.list_routable_agent_ids(production_mode=True):
        return []
    return [f"step {step.step_id!r}: no agent is routable in production for a step without agent_id"]
