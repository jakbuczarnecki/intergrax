# © Artur Czarnecki. All rights reserved.

"""The pinned plan of the agent under test: two independent nodes and one node depending on both.

Every task and every arm runs this topology. How the admitted surfaces can act on it:
``merge_strategy`` decides whether the final response is the composer output alone (``last_wins``)
or all node outputs labelled by agent (``concat``); ``max_parallel_nodes`` 1 runs the two
independent nodes one after the other instead of together. Results hold for this topology only.
"""

from __future__ import annotations

import sys
from pathlib import Path

from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.nexus.task_classifier import TaskClassification
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task

# Tier-2 agents are imported by package name (as the maintenance gates do).
_AGENTS = str(Path(__file__).resolve().parents[3] / "agents")
if _AGENTS not in sys.path:
    sys.path.insert(0, _AGENTS)

from lab.plan_agents import (  # noqa: E402
    ANALYST_ROLE,
    COMPOSER_ROLE,
    REVIEWER_ROLE,
    LabPlanAgent,
    PlanRole,
)

__all__ = [
    "COMPOSER_ROLE",
    "MODEL_CALLS_PER_EXECUTION",
    "ROLES",
    "LabPlanAgent",
    "PinnedLabPlanner",
    "planner_digest",
]

ROLES: tuple[PlanRole, ...] = (ANALYST_ROLE, REVIEWER_ROLE, COMPOSER_ROLE)
MODEL_CALLS_PER_EXECUTION = len(ROLES)

# (step id, role, step ids it depends on)
_TOPOLOGY: tuple[tuple[str, PlanRole, tuple[str, ...]], ...] = (
    ("analysis", ANALYST_ROLE, ()),
    ("review", REVIEWER_ROLE, ()),
    ("composition", COMPOSER_ROLE, ("analysis", "review")),
)
_CRITERIA = ("non_empty_summary",)


def planner_digest() -> str:
    """Digest of the topology and the role instructions; part of the agent-under-test revision."""
    return stable_payload_hash(
        {
            "steps": [
                {
                    "step_id": step_id,
                    "agent_id": role.agent_id,
                    "instruction": role.instruction,
                    "depends_on": list(depends_on),
                }
                for step_id, role, depends_on in _TOPOLOGY
            ],
            "validation_criteria": list(_CRITERIA),
        }
    )


class PinnedLabPlanner:
    """Deterministic ``NexusTaskPlannerProtocol``: the same plan for every task."""

    def plan(self, task: Task, registry: AgentRegistryRead) -> NexusPlan:
        missing = [role.agent_id for role in ROLES if not registry.has(role.agent_id)]
        if missing:
            raise ValueError(f"the pinned plan needs unregistered agents: {', '.join(missing)}")
        return NexusPlan(
            task_id=task.task_id,
            classification=TaskClassification.MULTI_AGENT.value,
            steps=[
                PlanStep(
                    step_id=step_id,
                    agent_id=role.agent_id,
                    capability=role.capability,
                    description=role.name,
                    depends_on=list(depends_on),
                )
                for step_id, role, depends_on in _TOPOLOGY
            ],
            validation_criteria=list(_CRITERIA),
        )
