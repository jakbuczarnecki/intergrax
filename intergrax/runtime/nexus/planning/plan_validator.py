# © Artur Czarnecki. All rights reserved.

"""Nexus plan structural validation (COG-1.3 / ORCH-CONFIG.10)."""

from __future__ import annotations

from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead


def validate_nexus_plan(
    plan: NexusPlan,
    registry: AgentRegistryRead,
    *,
    production_mode: bool = False,
) -> list[str]:
    """
    Return human-readable validation errors for ``plan``.

    Checks unknown ``depends_on`` references and unregistered ``agent_id`` values. With
    ``production_mode`` it also refuses a step naming an agent the production router would refuse
    (registered, not routable) and a step without an agent when nothing routable could serve it.
    """
    if not plan.steps:
        return []

    errors: list[str] = []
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
