# © Artur Czarnecki. All rights reserved.

"""Nexus plan structural validation (COG-1.3 / ORCH-CONFIG.10)."""

from __future__ import annotations

from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead

# Stable codes that end the graph and field errors, so a repair or a comparison can group them.
PLAN_ERROR_MISSING_STEP_ID = "missing_step_id"
PLAN_ERROR_DUPLICATE_STEP = "duplicate_step"
PLAN_ERROR_DUPLICATE_DEPENDENCY = "duplicate_dependency"
PLAN_ERROR_DEPENDENCY_CYCLE = "dependency_cycle"


def validate_nexus_plan(
    plan: NexusPlan,
    registry: AgentRegistryRead,
    *,
    production_mode: bool = False,
) -> list[str]:
    """
    Return human-readable validation errors for ``plan``.

    Checks the step graph (blank or duplicate step ids, unknown or repeated ``depends_on`` references,
    cycles) and unregistered ``agent_id`` values. With
    ``production_mode`` it also refuses a step naming an agent the production router would refuse
    (registered, not routable) and a step without an agent when nothing routable could serve it.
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

    return errors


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
