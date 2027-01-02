# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Generic model-backed Reflex agents of a plan: working nodes and a node that combines them.

The instructions name a role only; no task, answer or category of any dataset appears here. Each
agent makes exactly one model call per node, on the adapter it is given.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from intergrax.agents.authoring.acp_stub_reflex import (
    build_agent_runtime_context,
    evaluate_complete,
    perceive_run_input,
    reason_passthrough,
)
from intergrax.agents.authoring.patterns.reflex import ReflexAgent
from intergrax.agents.authoring.patterns.types import AgentEvaluation, Observation, ReasoningResult
from intergrax.contracts.agent_contract_meta import AgentContract, AgentRiskLevel
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
from intergrax.contracts.agent_step_context import AgentStepContext
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.task_envelope import TaskEnvelope
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest


@dataclass(frozen=True, slots=True)
class PlanRole:
    agent_id: str
    name: str
    capability: str
    instruction: str


ANALYST_ROLE = PlanRole(
    "lab_analyst",
    "Lab Analyst",
    "lab.plan.analysis",
    "You analyze the request. Work out what is asked and solve it step by step, then state your result.",
)
REVIEWER_ROLE = PlanRole(
    "lab_reviewer",
    "Lab Reviewer",
    "lab.plan.review",
    "You check the request independently. List the constraints and pitfalls that apply, then state your result.",
)
COMPOSER_ROLE = PlanRole(
    "lab_composer",
    "Lab Composer",
    "lab.plan.composition",
    "You give the final answer to the request. Use the prior outputs as evidence and answer only what is "
    "asked, in exactly the requested form.",
)


class LabPlanAgent(ReflexAgent):
    """One model call over the node input; dependency outputs arrive inside that input."""

    def __init__(self, role: PlanRole, llm_adapter: LLMAdapter, *, temperature: float, max_output_tokens: int) -> None:
        self._role = role
        self._llm_adapter = llm_adapter
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        # The base class declares these per class; one class serves every role here.
        self.contract_id = role.agent_id  # pyright: ignore[reportAttributeAccessIssue]
        self.capabilities = (role.capability,)  # pyright: ignore[reportAttributeAccessIssue]

    def get_contract(self) -> AgentContract:
        return AgentContract(
            id=self._role.agent_id,
            name=self._role.name,
            description="Generic model-backed plan node.",
            version="0.1.0",
            capabilities=[self._role.capability],
            risk_level=AgentRiskLevel.LOW,
            lifecycle_state=AgentLifecycleState.STAGING,
            owner_team="platform",
            max_steps=1,
            cognitive_pattern=self.cognitive_pattern,
            pattern_version=self.pattern_version,
        )

    def can_handle(self, task: TaskEnvelope) -> CapabilityMatchResult:
        _ = task
        return CapabilityMatchResult(
            matched=True,
            agent_id=self._role.agent_id,
            matched_capabilities=[self._role.capability],
            score=1.0,
            rationale="plan node",
        )

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        return build_agent_runtime_context(request, self._llm_adapter)

    async def perceive(self, step_ctx: AgentStepContext) -> Observation:
        return perceive_run_input(step_ctx, self)

    async def reason(self, step_ctx: AgentStepContext, observation: Observation) -> ReasoningResult:
        return reason_passthrough(step_ctx, observation)

    async def act(self, step_ctx: AgentStepContext, reasoning: ReasoningResult) -> dict[str, object]:
        messages = [
            ChatMessage(role="system", content=self._role.instruction),
            ChatMessage(role="user", content=reasoning.thought),
        ]
        # The adapter call blocks: it runs on a worker thread (context variables are copied), so the
        # graph executor's parallelism limit really decides which nodes overlap.
        response = await asyncio.to_thread(
            self._llm_adapter.generate_messages,
            messages,
            temperature=self._temperature,
            max_tokens=self._max_output_tokens,
            run_id=step_ctx.run_id,
        )
        text = response.content or ""
        return {"summary": text, "answer": text, "run_id": step_ctx.run_id}

    def evaluate(self, step_ctx: AgentStepContext, output: dict[str, object]) -> AgentEvaluation:
        return evaluate_complete(step_ctx, output, reason="plan_node_complete")
