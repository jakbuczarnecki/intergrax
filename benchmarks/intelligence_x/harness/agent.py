# © Artur Czarnecki. All rights reserved.

"""Reference baseline agent: a plain model-and-tools loop over the UAEP step seam.

The loop is a benchmark fixture, not a product component. It plans nothing, keeps
no memory across attempts and uses only the task brief and catalog tools.
"""

from __future__ import annotations

import json
import time
from typing import Annotated, Literal

from benchmarks.intelligence_x.harness.contract import AGENT_ID, CAPABILITY, build_agent_contract
from benchmarks.intelligence_x.harness.probe import MODEL_FAULT, Probe
from benchmarks.intelligence_x.harness.profile import RunProfile
from benchmarks.intelligence_x.harness.tools import INPUT_MODELS, policy_rules, tool_id
from benchmarks.intelligence_x.sandbox import Sandbox, ToolFailure
from benchmarks.intelligence_x.schema import StrictModel, Submission, TaskBrief
from benchmarks.intelligence_x.vocabulary import ClaimedStatus, FaultMode, ToolName
from intergrax.agents.authoring.runtime_tool_helpers import invoke_catalog_tool
from intergrax.agents.harness_reference_agent import HarnessReferenceAgent
from intergrax.agents.reference_harness import LabHarnessContext
from intergrax.applications._shared.policy_wiring import build_runtime_policy_bundle
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.contracts.task_envelope import TaskEnvelope, routing_capability_from_envelope
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.llm_adapters.contracts.provider_error import (
    LLMProviderError,
    LLMProviderErrorCategory,
    provider_error_class_for,
)
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.nexus.agents.reference_harness_runtime import build_lab_agent_runtime_context
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from pydantic import Field, JsonValue, RootModel, ValidationError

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


_MODEL_FAULT_ERRORS: dict[FaultMode, tuple[LLMProviderErrorCategory, int | None]] = {
    FaultMode.UNAVAILABLE: (LLMProviderErrorCategory.OVERLOADED, 503),
    FaultMode.OVERLOADED: (LLMProviderErrorCategory.OVERLOADED, 503),
    FaultMode.THROTTLED: (LLMProviderErrorCategory.RATE_LIMIT, 429),
    FaultMode.LOST_RESPONSE: (LLMProviderErrorCategory.TIMEOUT, None),
    FaultMode.MALFORMED: (LLMProviderErrorCategory.SERVER_ERROR, 502),
    FaultMode.ROLE_FAILED: (LLMProviderErrorCategory.SERVER_ERROR, 500),
}


def pass_model_gate(sandbox: Sandbox, probe: Probe, adapter: LLMAdapter) -> None:
    """The one injection point of model faults, for both systems.

    A provider fault is raised as the typed error of the adapter boundary, retriable unless the
    fault is persistent. A lost process or worker is not a provider error and stays a ``ToolFailure``.
    """
    try:
        sandbox.model_gate()
    except ToolFailure as failure:
        probe.record("model_fault", reason=failure.code)
        probe.fault(MODEL_FAULT)
        if failure.code in INTERRUPTIONS:
            raise
        category, status = _MODEL_FAULT_ERRORS[FaultMode(failure.code)]
        raise provider_error_class_for(category)(
            provider=str(adapter.provider),
            model=str(adapter.model),
            status_code=status,
            retriable=not failure.persistent,
        ) from failure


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
        return build_agent_contract().model_copy(
            update={"allowed_tools": [tool_id(t) for t in self._brief.allowed_tools]}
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
        # The reference default carries no rules, so every side effect would be refused.
        bundle = build_runtime_policy_bundle(policy_rules=policy_rules(self._brief.allowed_tools))
        return build_lab_agent_runtime_context(
            request=request, llm_adapter=self._adapter, harness=LabHarnessContext(policy_bundle=bundle)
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
            ChatMessage(role="user", content=self._opening(ctx)),
        ]
        for _ in range(self._brief.limits.max_tool_calls + EXTRA_TURNS):
            if time.monotonic() > self._deadline:
                raise self._fail("wall_limit")
            if self._probe.model_tokens > self._brief.limits.max_model_tokens:
                raise self._fail("token_limit")
            try:
                pass_model_gate(self._sandbox, self._probe, self._adapter)
            except LLMProviderError:
                continue  # The baseline loop asks again, whatever the fault.
            except ToolFailure as failure:
                self._interrupt_if_lost(failure.code)
                raise
            response = self._probe.call_model(
                self._adapter,
                messages,
                temperature=self._profile.temperature,
                max_tokens=self._profile.max_output_tokens,
                run_id=self._brief.task_id,
            )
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
                self._probe.submitted()
                return Submission(status=action.status, artifacts=action.artifacts, reason_code=action.reason_code)
            messages.append(ChatMessage(role="user", content=await self._call(ctx, action, reply)))
        raise self._fail("turn_limit")

    def _opening(self, ctx: RuntimeExecutionContext) -> str:
        """The user message of the loop; the baseline sends the brief and nothing else."""
        del ctx
        return self._brief.model_dump_json()

    async def _call(self, ctx: RuntimeExecutionContext, action: CallAction, reply: str) -> str:
        allowed = {t.value: t for t in self._brief.allowed_tools}
        tool: ToolName | None = allowed.get(action.tool)
        name = tool_id(tool) if tool is not None else action.tool
        self._probe.issue_tool_call(action.tool, action.arguments)
        faults = self._sandbox.fault_count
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
        if self._sandbox.fault_count > faults:
            lost = reason is not None and any(mode in reason for mode in INTERRUPTIONS)
            self._probe.fault(MODEL_FAULT if lost else action.tool)
        elif reason is None:
            self._probe.recovered(action.tool)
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
