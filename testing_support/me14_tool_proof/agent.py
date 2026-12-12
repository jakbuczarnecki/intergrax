# © Artur Czarnecki. All rights reserved.

"""Single-step ME-14 proof agent; metadata comes from the sibling ``contract`` module."""

from __future__ import annotations

from intergrax.agents.authoring.runtime_tool_helpers import invoke_catalog_tool
from intergrax.agents.harness_reference_agent import HarnessReferenceAgent
from intergrax.agents.reference_harness import default_reference_harness
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.nexus.agents.reference_harness_runtime import (
    build_lab_agent_runtime_context,
)
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.responses.response_schema import RuntimeRequest
from intergrax.runtime.task.task import TaskContext

from testing_support.builder import FakeLLMAdapter
from testing_support.canonical_me14_echo_tool import ME14_TOOL_LOGICAL_ID
from testing_support.me14_tool_proof.contract import (
    ME14_PROOF_AGENT_ID,
    ME14_PROOF_CAPABILITY,
    build_agent_contract,
)


class Me14ToolProofAgent(HarnessReferenceAgent):
    """Single-step UAEP agent that invokes one activated catalog tool."""

    contract_id = ME14_PROOF_AGENT_ID
    agent_name = "ME-14 Tool Proof Agent"
    agent_description = "Invokes activated marketplace tool via UAEP"
    capabilities = (ME14_PROOF_CAPABILITY,)

    def __init__(self, *, tool_id: str | None = None) -> None:
        self._tool_id = tool_id or ME14_TOOL_LOGICAL_ID

    def get_contract(self) -> AgentContract:
        return build_agent_contract().model_copy(update={"allowed_tools": [self._tool_id]})

    def can_handle(self, task_context: TaskContext) -> CapabilityMatchResult:
        if task_context.capability in (None, ME14_PROOF_CAPABILITY):
            return CapabilityMatchResult(
                matched=True,
                agent_id=self.contract_id,
                matched_capabilities=[ME14_PROOF_CAPABILITY],
                score=1.0,
                rationale="me14 tool proof agent",
            )
        return CapabilityMatchResult(matched=False, rationale="capability not supported")

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        return build_lab_agent_runtime_context(
            request=request,
            llm_adapter=FakeLLMAdapter(),
            harness=default_reference_harness(),
        )

    def get_steps(self, context: RuntimeContext) -> list[AgentStep]:
        del context
        return [AgentStep(step_id="invoke_tool", step_name="Invoke ME-14 proof tool")]

    async def run_step(
        self,
        step: AgentStep,
        ctx: RuntimeExecutionContext,
    ) -> StepOutput:
        del step
        payload = await invoke_catalog_tool(
            ctx,
            tool_name=self._tool_id,
            agent_id=ME14_PROOF_AGENT_ID,
            step_id="invoke_tool",
            tool_input={"message": "ping"},
        )
        result_text = str(payload.get("result", ""))
        if not result_text and payload.get("status") != "success":
            raise RuntimeError(f"catalog tool invocation failed: {payload}")
        if not result_text:
            result_text = str(payload.get("reason", payload))
        return StepOutput(
            step_id="invoke_tool",
            summary=result_text,
            data={"answer": result_text, "result": result_text},
        )
