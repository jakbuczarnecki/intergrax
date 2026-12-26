# © Artur Czarnecki. All rights reserved.

"""Bridge LLM output to ``NexusPlan`` for ``planner_kind=engine`` (Phase FLOW-1 / COG-1.*)."""

from __future__ import annotations

import json
import re

from intergrax.contracts.reasoning_failure import ReasoningFailureKind
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.runtime.nexus.planning.nexus_plan_bridge import (
    build_nexus_plan_unified,
    build_planner_build_debug,
)
from intergrax.runtime.nexus.planning.nexus_planner_prompts import nexus_task_planner_prompt
from intergrax.runtime.nexus.planning.plan_loop_models import (
    PLAN_REPAIR_REQUEST_METADATA_KEY,
    PLAN_REPAIR_SUPPORTED_METADATA_KEY,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, TaskPlanner
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task


def build_nexus_plan_from_llm(
    task: Task,
    registry: AgentRegistryRead,
    llm_adapter: LLMAdapter,
    *,
    fallback: TaskPlanner,
    planner_prompt_id: str = "nexus_task_planner",
    planner_parse_retries: int = 0,
) -> NexusPlan:
    """
    Ask the configured LLM for a structured multi-step Nexus plan.

    A repair request in ``task.metadata`` either adds the validator errors to the prompt or asks
    for the deterministic ``fallback`` plan without a model call.
    """
    repair = task.metadata.get(PLAN_REPAIR_REQUEST_METADATA_KEY) or {}
    if repair.get("use_fallback"):
        plan = fallback.plan(task, registry)
        metadata = dict(plan.plan_metadata)
        metadata.update(
            build_planner_build_debug(
                planner_source="engine",
                used_fallback=True,
                failure_kind=ReasoningFailureKind.PLANNER_VALIDATION_FAILED,
            )
        )
        return plan.model_copy(update={"plan_metadata": metadata})
    agent_ids = registry.list_routable_agent_ids(production_mode=fallback.production_mode)
    prompt = nexus_task_planner_prompt(
        prompt_id=planner_prompt_id,
        agent_ids=list(agent_ids),
        task_message=task.message,
        capability=task.context.capability or "",
        classification=task.classification or "",
    )
    if repair.get("errors"):
        rejected = "\n".join(f"- {error}" for error in repair["errors"])
        prompt = (
            f"{prompt}\n\nThe previous plan was rejected by the plan validator:\n{rejected}\n"
            "Return a corrected plan in the same JSON format."
        )
    plan, debug = build_nexus_plan_unified(
        task,
        registry,
        llm_adapter,
        fallback=fallback,
        prompt_text=prompt,
        planner_source="engine",
        planner_parse_retries=planner_parse_retries,
    )
    metadata = dict(plan.plan_metadata)
    metadata.update(
        build_planner_build_debug(
            planner_source=debug.planner_source,
            used_fallback=debug.used_fallback,
            failure_kind=debug.failure_kind,
            raw_preview=debug.raw_preview,
        )
    )
    if agent_ids:
        metadata[PLAN_REPAIR_SUPPORTED_METADATA_KEY] = "true"
    return plan.model_copy(update={"plan_metadata": metadata})


def _extract_json_object(raw: str) -> dict[str, object] | None:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match is None:
        return None
    try:
        loaded = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(loaded, dict):
        return loaded
    return None
