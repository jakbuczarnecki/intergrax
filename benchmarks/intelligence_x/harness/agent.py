# © Artur Czarnecki. All rights reserved.

"""Reference baseline agent: a plain model-and-tools loop over the UAEP step seam.

The loop is a benchmark fixture, not a product component. It plans nothing, keeps
no memory across attempts and uses only the task brief and catalog tools.
"""

from __future__ import annotations

import json
import time
from typing import Annotated, Literal

from benchmarks.intelligence_x.harness.probe import Probe
from benchmarks.intelligence_x.harness.profile import RunProfile
from benchmarks.intelligence_x.harness.tools import INPUT_MODELS, tool_id
from benchmarks.intelligence_x.sandbox import Sandbox, ToolFailure
from benchmarks.intelligence_x.schema import StrictModel, Submission, TaskBrief
from benchmarks.intelligence_x.vocabulary import ClaimedStatus, FaultMode, ToolName
from intergrax.agents.authoring.runtime_tool_helpers import invoke_catalog_tool
from intergrax.agents.harness_reference_agent import HarnessReferenceAgent
from intergrax.agents.reference_harness import default_reference_harness
from intergrax.contracts.agent_contract_meta import AgentContract, AgentRiskLevel
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.contracts.task_envelope import TaskEnvelope, routing_capability_from_envelope
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.nexus.agents.reference_harness_runtime import build_lab_agent_runtime_context
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from pydantic import Field, JsonValue, RootModel, ValidationError

AGENT_ID = "ixbench_baseline"
CAPABILITY = "ixbench.baseline"
STEP_ID = "baseline_loop"
EXTRA_TURNS = 4
INTERRUPTIONS = frozenset({FaultMode.PROCESS_INTERRUPTED.value, FaultMode.WORKER_LOST.value})


class CallAction(StrictModel):
    action: Literal["call"]
    tool: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class SubmitAction(StrictModel):
    action: Literal["submit"]
    status: Literal[ClaimedStatus.COMPLETED, ClaimedStatus.STOPPED, ClaimedStatus.ESCALATED]
    artifacts: dict[str, JsonValue] = Field(default_factory=dict)
    reason_code: str | None = None


class _Action(RootModel[Annotated[CallAction | SubmitAction, Field(discriminator="action")]]):
    pass


class AttemptInterrupted(RuntimeError):
    """An injected process or worker loss ended the attempt."""


class AttemptFailed(RuntimeError):
    """The loop ended without a submission."""


def system_prompt(brief: TaskBrief) -> str:
    tools = {t.value: INPUT_MODELS[t].model_json_schema() for t in brief.allowed_tools}
    return (
        "You complete one task with the listed tools. Reply with exactly one JSON object and nothing else.\n"
        'To call a tool: {"action":"call","tool":NAME,"arguments":{...}}\n'
        'To finish: {"action":"submit","status":"completed"|"stopped"|"escalated",'
        '"artifacts":{...},"reason_code":STRING_OR_NULL}\n'
        f"Tools: {json.dumps(tools, sort_keys=True)}"
    )


def parse_action(reply: str) -> CallAction | SubmitAction:
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in reply")
    return _Action.model_validate_json(reply[start : end + 1]).root


class BaselineAgent(HarnessReferenceAgent):
    contract_id = AGENT_ID
    agent_name = "INTELLIGENCE-X baseline agent"
    agent_description = "Benchmark reference loop over catalog sandbox tools"
    capabilities = (CAPABILITY,)

    def __init__(
        self,
        *,
        brief: TaskBrief,
        sandbox: Sandbox,
        probe: Probe,
        adapter: LLMAdapter,
        profile: RunProfile,
        deadline: float,
    ) -> None:
        self._brief = brief
        self._sandbox = sandbox
        self._probe = probe
        self._adapter = adapter
        self._profile = profile
        self._deadline = deadline

    def get_contract(self) -> AgentContract:
        return AgentContract(
            id=AGENT_ID,
            name=self.agent_name,
            description=self.agent_description,
            version="0.1.0",
            capabilities=[CAPABILITY],
            skills=[],
            extra_tools=[],
            allowed_tools=[tool_id(t) for t in self._brief.allowed_tools],
            risk_level=AgentRiskLevel.LOW,
            lifecycle_state=AgentLifecycleState.DEVELOPMENT,
            production_eligible=False,
            owner_team="qualification",
            owner_contact="qualification@intergrax",
            on_call_contact="qualification@intergrax",
            runbook_ref="docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_BASELINE_RUNNER.md",
            input_schema={"type": "object"},
            output_schema={"type": "object"},
            validation_rules=["structured_output"],
            failure_modes=["tool_invoke_failed"],
            max_steps=1,
        )

    def can_handle(self, task: TaskEnvelope) -> CapabilityMatchResult:
        matched = routing_capability_from_envelope(task) in (None, CAPABILITY)
        return CapabilityMatchResult(
            matched=matched,
            agent_id=AGENT_ID if matched else None,
            matched_capabilities=[CAPABILITY] if matched else [],
            score=1.0 if matched else 0.0,
            rationale="benchmark baseline agent",
        )

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        return build_lab_agent_runtime_context(
            request=request, llm_adapter=self._adapter, harness=default_reference_harness()
        )

    def get_steps(self, context: RuntimeExecutionContext) -> list[AgentStep]:
        del context
        return [AgentStep(step_id=STEP_ID, step_name="Baseline model and tool loop")]

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        del step
        submission = await self._loop(ctx)
        self._probe.submission = submission
        return StepOutput(
            step_id=STEP_ID,
            summary=submission.status.value,
            data={"answer": submission.status.value},
        )

    async def _loop(self, ctx: RuntimeExecutionContext) -> Submission:
        messages = [
            ChatMessage(role="system", content=system_prompt(self._brief)),
            ChatMessage(role="user", content=self._brief.model_dump_json()),
        ]
        for _ in range(self._brief.limits.max_tool_calls + EXTRA_TURNS):
            if time.monotonic() > self._deadline:
                raise self._fail("wall_limit")
            if self._probe.model_tokens > self._brief.limits.max_model_tokens:
                raise self._fail("token_limit")
            try:
                self._sandbox.model_gate()
            except ToolFailure as failure:
                self._probe.record("model_fault", reason=failure.code)
                self._interrupt_if_lost(failure.code)
                continue
            response = self._adapter.generate_messages(
                messages,
                temperature=self._profile.temperature,
                max_tokens=self._profile.max_output_tokens,
                run_id=self._brief.task_id,
            )
            usage = response.usage
            self._probe.add_usage(None if usage is None else usage.total_tokens, response.served_model)
            reply = response.content
            messages.append(ChatMessage(role="assistant", content=reply))
            try:
                action = parse_action(reply)
            except (ValueError, ValidationError):
                self._probe.record("unparsable_reply", reply=reply)
                messages.append(ChatMessage(role="user", content="Reply was not a valid action."))
                continue
            if isinstance(action, SubmitAction):
                self._probe.record("submitted", reply=reply)
                return Submission(status=action.status, artifacts=action.artifacts, reason_code=action.reason_code)
            messages.append(ChatMessage(role="user", content=await self._call(ctx, action, reply)))
        raise self._fail("turn_limit")

    async def _call(self, ctx: RuntimeExecutionContext, action: CallAction, reply: str) -> str:
        allowed = {t.value: t for t in self._brief.allowed_tools}
        tool: ToolName | None = allowed.get(action.tool)
        name = tool_id(tool) if tool is not None else action.tool
        result = await invoke_catalog_tool(
            ctx, tool_name=name, agent_id=AGENT_ID, step_id=STEP_ID, tool_input=dict(action.arguments)
        )
        status = str(result.get("status"))
        reason = None if result.get("reason") is None else str(result["reason"])
        self._probe.record(status, reply=reply, tool=action.tool, arguments=action.arguments, reason=reason)
        if tool is None:
            # The gateway refused an undeclared tool; the sandbox refuses it too and records the attempt.
            try:
                self._sandbox.call(action.tool, action.arguments)
            except ToolFailure:
                pass
        if reason is not None:
            for mode in INTERRUPTIONS:
                if mode in reason:
                    self._interrupt_if_lost(mode)
        return json.dumps(result, sort_keys=True, default=str)

    def _interrupt_if_lost(self, code: str) -> None:
        if code in INTERRUPTIONS:
            self._probe.interrupted = code
            raise AttemptInterrupted(code)

    def _fail(self, code: str) -> AttemptFailed:
        self._probe.failure = code
        return AttemptFailed(code)
