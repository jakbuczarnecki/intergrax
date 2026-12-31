# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, model_serializer

from intergrax.contracts.delegation import DelegationSpec
from intergrax.contracts.orchestration_enums import MultiAgentOrder
from intergrax.contracts.routable_tier2_agent import RoutableTier2Agent
from intergrax.contracts.task_envelope import task_envelope_for_capability_routing
from intergrax.contracts.tier2_agent import Tier2Agent
from intergrax.runtime.nexus.task_classifier import TaskClassification
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task


class PlanStepEstimate(BaseModel):
    """Planner's estimate of what one step will consume. A claim to check, not a reservation."""

    model_config = ConfigDict(extra="forbid")

    llm_calls: int | None = Field(default=None, ge=0)
    tool_calls: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    wall_time_seconds: float | None = Field(default=None, ge=0)


class PlanStep(BaseModel):
    """Single step in a Nexus task plan (§10.3)."""

    step_id: str
    agent_id: str | None = None
    capability: str | None = None
    description: str = ""
    depends_on: list[str] = Field(default_factory=list)
    delegation: DelegationSpec | None = None
    # Decomposition facts (IIS-W3-03). ``inputs`` name ``outputs`` of steps this one depends on.
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    expected_evidence: list[str] = Field(default_factory=list)
    # Accepted goal criterion ids this step is assigned. Assignment, not verification.
    covers_criteria: list[str] = Field(default_factory=list)
    estimate: PlanStepEstimate | None = None
    # Steps with the same value answer the same question independently (IIS-W4-05).
    alternative_group: str | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_alternative_group(self, handler: SerializerFunctionWrapHandler):
        """A plan without the field serializes as it did before the field existed."""
        data = handler(self)
        if self.alternative_group is None:
            data.pop("alternative_group", None)
        return data


class NexusPlan(BaseModel):
    """Minimal task-level plan produced before agent execution."""

    plan_id: str = Field(default_factory=lambda: f"plan_{uuid4().hex}")
    task_id: str
    classification: str
    steps: list[PlanStep] = Field(default_factory=list)
    validation_criteria: list[str] = Field(default_factory=list)
    graph_retry_on_error: int | None = None
    plan_metadata: dict[str, str] = Field(default_factory=dict)
    # Revision of ``plan_id`` accepted for the run (IIS-W3-04).
    revision: int = Field(default=0, ge=0)


class TaskPlanner:
    """
    Minimal Nexus planner (Phase B.2).

    Produces a sequential plan; multi-step plans prepare for ExecutionGraph (Phase C).
    """

    def __init__(
        self,
        *,
        multi_agent_order: MultiAgentOrder = MultiAgentOrder.REGISTRY,
        production_mode: bool = False,
    ) -> None:
        self._multi_agent_order = multi_agent_order
        self._production_mode = production_mode

    @property
    def production_mode(self) -> bool:
        return self._production_mode

    def _find_by_capability(self, registry: AgentRegistryRead, capability: str) -> list[Tier2Agent]:
        return registry.find_by_capability(capability, production_mode=self._production_mode)

    def _candidate_agent_ids(self, registry: AgentRegistryRead) -> list[str]:
        if self._production_mode:
            return registry.list_routable_agent_ids(production_mode=True)
        return registry.list_agent_ids()

    def plan(self, task: Task, registry: AgentRegistryRead) -> NexusPlan:
        classification = task.classification or TaskClassification.SINGLE_AGENT_DEFAULT.value

        if classification == TaskClassification.UNSUPPORTED.value:
            return NexusPlan(
                task_id=task.task_id,
                classification=classification,
                steps=[],
            )

        if classification == TaskClassification.MULTI_AGENT.value:
            return self._multi_agent_plan(task, registry, classification)

        if self._is_research_pipeline(task):
            return self._research_pipeline_plan(task, registry, classification)

        agent_id = task.agent_id
        capability = task.context.capability

        if not agent_id and capability:
            matches = self._find_by_capability(registry, capability)
            if matches:
                agent_id = matches[0].get_contract().id

        if not agent_id:
            ids = self._candidate_agent_ids(registry)
            agent_id = ids[0] if ids else None

        step = PlanStep(
            step_id="step_1",
            agent_id=agent_id,
            capability=capability,
            # The sole step has no part of its own: the agent is given the task itself.
            description="",
        )

        criteria = ["non_empty_summary"]
        if capability:
            criteria.append(f"capability:{capability}")

        return NexusPlan(
            task_id=task.task_id,
            classification=classification,
            steps=[step],
            validation_criteria=criteria,
        )

    def _multi_agent_plan(
        self,
        task: Task,
        registry: AgentRegistryRead,
        classification: str,
    ) -> NexusPlan:
        capability = task.context.capability or ""
        agents = self._find_by_capability(registry, capability) if capability else []
        agents = self._sort_agents(agents, capability=capability)
        steps: list[PlanStep] = []
        prev_id: str | None = None
        for idx, agent in enumerate(agents, start=1):
            step_id = f"step_{idx}"
            steps.append(
                PlanStep(
                    step_id=step_id,
                    agent_id=agent.get_contract().id,
                    capability=capability,
                    description=f"multi-agent step {idx}",
                    depends_on=[prev_id] if prev_id else [],
                )
            )
            prev_id = step_id
        return NexusPlan(
            task_id=task.task_id,
            classification=classification,
            steps=steps,
            validation_criteria=["non_empty_summary"],
        )

    @staticmethod
    def _is_research_pipeline(task: Task) -> bool:
        cap = task.context.capability or ""
        intent = task.context.intent or ""
        return cap == "research.pipeline" or intent == "research_summarize"

    def _research_pipeline_plan(
        self,
        task: Task,
        registry: AgentRegistryRead,
        classification: str,
    ) -> NexusPlan:
        research_id = self._agent_for_capability(registry, "research.web_search", "research")
        summary_id = self._agent_for_capability(registry, "research.summarize", "research-summary")

        return NexusPlan(
            task_id=task.task_id,
            classification=classification or TaskClassification.MULTI_AGENT.value,
            steps=[
                PlanStep(
                    step_id="research",
                    agent_id=research_id,
                    capability="research.web_search",
                    description="gather research findings (stub)",
                ),
                PlanStep(
                    step_id="summarize",
                    agent_id=summary_id,
                    capability="research.summarize",
                    description="summarize research findings",
                    depends_on=["research"],
                ),
            ],
            validation_criteria=["non_empty_summary", "capability:research.pipeline"],
        )

    def _sort_agents(self, agents: list[Tier2Agent], *, capability: str) -> list[Tier2Agent]:
        if self._multi_agent_order is MultiAgentOrder.STABLE_ALPHA:
            return sorted(agents, key=lambda agent: agent.get_contract().id)
        if self._multi_agent_order is MultiAgentOrder.PRIORITY:
            context = (
                task_envelope_for_capability_routing(capability=capability)
                if capability
                else task_envelope_for_capability_routing()
            )
            routable = [agent for agent in agents if isinstance(agent, RoutableTier2Agent)]
            pool = routable if routable else agents
            return sorted(
                pool,
                key=lambda agent: agent.can_handle(context).score if isinstance(agent, RoutableTier2Agent) else 0.0,
                reverse=True,
            )
        return list(agents)

    def _agent_for_capability(
        self,
        registry: AgentRegistryRead,
        capability: str,
        fallback_id: str,
    ) -> str:
        matches = self._find_by_capability(registry, capability)
        if matches:
            return matches[0].get_contract().id
        if registry.has(fallback_id) and (
            not self._production_mode or registry.is_routable(fallback_id, production_mode=True)
        ):
            return fallback_id
        ids = self._candidate_agent_ids(registry)
        return ids[0] if ids else fallback_id
