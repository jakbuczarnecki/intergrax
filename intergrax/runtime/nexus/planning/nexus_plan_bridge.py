# © Artur Czarnecki. All rights reserved.

"""Shared Nexus plan build path (COG-1.1 / COG-1.2)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from intergrax.contracts.accepted_goal import AcceptedGoal
from intergrax.contracts.reasoning_failure import ReasoningFailureKind
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.llm_adapters.contracts.provider_error import LLMProviderError, LLMProviderErrorCategory
from intergrax.runtime.nexus.planning.plan_revision import DESIGN_ASSUMPTIONS_PLAN_METADATA_KEY
from intergrax.runtime.nexus.planning.task_planner import (
    NexusPlan,
    PlanStep,
    PlanStepEstimate,
    TaskPlanner,
)
from intergrax.runtime.nexus.task_classifier import TaskClassification
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task

_MAX_ASSUMPTIONS = 5


class _LlmPlanStepPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_id: str | None = None
    capability: str | None = None
    description: str = ""
    depends_on: list[str] = Field(default_factory=list)
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    expected_evidence: list[str] = Field(default_factory=list)
    covers_criteria: list[str] = Field(default_factory=list)
    estimate: PlanStepEstimate | None = None
    alternative_group: str | None = None


class _LlmNexusPlanPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[_LlmPlanStepPayload] = Field(default_factory=list)
    # Checked one by one: a malformed declaration is dropped and does not cost the plan.
    assumptions: list[object] = Field(default_factory=list)


class _LlmAssumptionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=120)
    statement: str = Field(min_length=1, max_length=300)
    step_ids: list[str] = Field(min_length=1)
    check_step_id: str


def _declared_design_assumptions(items: list[object], steps: list[PlanStep]) -> dict[str, object]:
    """The planner's declarations that name steps of this plan; a declaration proves nothing."""
    known = {step.step_id for step in steps}
    declared: dict[str, object] = {}
    for item in items:
        if len(declared) == _MAX_ASSUMPTIONS:
            break
        try:
            assumption = _LlmAssumptionPayload.model_validate(item)
        except ValidationError:
            continue
        if assumption.check_step_id in known and set(assumption.step_ids) <= known:
            declared[assumption.id] = assumption.model_dump(exclude={"id"})
    return declared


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


@dataclass(slots=True)
class PlannerBuildDebug:
    """Unified planner diagnostics surface (COG-1.2)."""

    planner_source: str
    used_fallback: bool = False
    failure_kind: ReasoningFailureKind | None = None
    raw_preview: str = ""


def build_planner_build_debug(
    *,
    planner_source: str,
    used_fallback: bool = False,
    failure_kind: ReasoningFailureKind | None = None,
    raw_preview: str = "",
) -> dict[str, str]:
    payload: dict[str, str] = {
        "planner_source": planner_source,
        "used_fallback": str(used_fallback).lower(),
    }
    if failure_kind is not None:
        payload["failure_kind"] = failure_kind.value
    if raw_preview:
        payload["raw_preview"] = raw_preview[:200]
    return payload


def plan_validation_criteria(task: Task, goal: AcceptedGoal | None = None) -> list[str]:
    """
    Criteria an LLM-proposed plan is validated against after execution.

    The single place where accepted goal criteria (IIS-W2-01) join the plan and the planner prompt.
    """
    criteria = ["non_empty_summary"]
    if task.context.capability:
        criteria.append(f"capability:{task.context.capability}")
    if goal is not None:
        criteria.extend(f"goal:{criterion.criterion_id}" for criterion in goal.success_criteria)
    return criteria


def _attempt_llm_plan_parse(
    raw: str,
) -> _LlmNexusPlanPayload | None:
    payload = _extract_json_object(raw)
    if payload is None:
        return None
    try:
        return _LlmNexusPlanPayload.model_validate(payload)
    except Exception:
        return None


# Typed categories that stay errors even when a status code made the adapter call them retriable.
_NEVER_TRANSIENT = frozenset({LLMProviderErrorCategory.QUOTA_EXHAUSTED, LLMProviderErrorCategory.UNKNOWN})


def build_nexus_plan_unified(
    task: Task,
    registry: AgentRegistryRead,
    llm_adapter: LLMAdapter,
    *,
    fallback: TaskPlanner,
    prompt_text: str,
    planner_source: str = "engine",
    planner_parse_retries: int = 0,
    goal: AcceptedGoal | None = None,
) -> tuple[NexusPlan, PlannerBuildDebug]:
    """Parse LLM JSON via shared extractor; annotate metadata for trace."""
    agent_ids = registry.list_routable_agent_ids(production_mode=fallback.production_mode)
    if not agent_ids:
        plan = fallback.plan(task, registry)
        return plan, PlannerBuildDebug(planner_source=planner_source, used_fallback=True)

    max_attempts = 1 + max(0, planner_parse_retries)
    raw = ""
    parsed: _LlmNexusPlanPayload | None = None
    from intergrax.runtime.nexus.context.routing_snapshot_sync import sync_routing_for_task_llm_call

    sync_routing_for_task_llm_call(task)
    provider_fault = False
    for _ in range(max_attempts):
        try:
            response = llm_adapter.generate_messages(
                [ChatMessage(role="user", content=prompt_text)],
                run_id=task.task_id,
            )
        except LLMProviderError as exc:
            # The adapter boundary classifies transience; anything else propagates.
            if not exc.retriable or exc.category in _NEVER_TRANSIENT:
                raise
            provider_fault = True
            continue
        provider_fault = False
        raw = response.content.strip()
        parsed = _attempt_llm_plan_parse(raw)
        if parsed is not None:
            break

    if parsed is None:
        plan = fallback.plan(task, registry)
        debug = PlannerBuildDebug(
            planner_source=planner_source,
            used_fallback=True,
            failure_kind=(
                ReasoningFailureKind.PLANNER_PROVIDER_UNAVAILABLE
                if provider_fault
                else ReasoningFailureKind.PLANNER_PARSE_FAILED
            ),
            raw_preview=raw,
        )
        return plan, debug

    if not parsed.steps:
        plan = fallback.plan(task, registry)
        return plan, PlannerBuildDebug(
            planner_source=planner_source,
            used_fallback=True,
            failure_kind=ReasoningFailureKind.PLANNER_FALLBACK,
        )

    proposal = {
        "proposed_steps": json.dumps(
            [
                item.model_dump(include={"agent_id", "depends_on"})
                | ({"capability": item.capability} if item.capability else {})
                for item in parsed.steps
            ],
        ),
    }
    known = set(agent_ids)
    steps: list[PlanStep] = []
    for index, item in enumerate(parsed.steps, start=1):
        if item.agent_id is not None and item.agent_id not in known:
            plan = fallback.plan(task, registry)
            plan = plan.model_copy(update={"plan_metadata": {**plan.plan_metadata, **proposal}})
            return plan, PlannerBuildDebug(
                planner_source=planner_source,
                used_fallback=True,
                failure_kind=ReasoningFailureKind.PLANNER_VALIDATION_FAILED,
            )
        steps.append(
            PlanStep(
                step_id=f"llm_step_{index}",
                agent_id=item.agent_id,
                capability=item.capability or task.context.capability,
                description=item.description or f"llm planned step {index}",
                depends_on=list(item.depends_on),
                inputs=list(item.inputs),
                outputs=list(item.outputs),
                expected_evidence=list(item.expected_evidence),
                covers_criteria=list(item.covers_criteria),
                estimate=item.estimate,
                alternative_group=item.alternative_group,
            )
        )

    criteria = plan_validation_criteria(task, goal)

    metadata = {**build_planner_build_debug(planner_source=planner_source), **proposal}
    assumptions = _declared_design_assumptions(parsed.assumptions, steps)
    if assumptions:
        metadata[DESIGN_ASSUMPTIONS_PLAN_METADATA_KEY] = json.dumps(assumptions)
    plan = NexusPlan(
        task_id=task.task_id,
        classification=task.classification or TaskClassification.SINGLE_AGENT_DEFAULT.value,
        steps=steps,
        validation_criteria=criteria,
        plan_metadata=metadata,
    )
    return plan, PlannerBuildDebug(planner_source=planner_source)
