# © Artur Czarnecki. All rights reserved.

"""Neutral cognitive-pattern UAEP step dispatch (no Nexus types)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from intergrax.agents.authoring.state_merge import extract_acp_state_blob
from intergrax.agents.authoring.step_outcome import StepOutcome
from intergrax.contracts.acp_metadata_keys import AcpRunContextKey
from intergrax.contracts.acp_state import ACP_STATE_KEY
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.agent_run_enums import StepNextAction, TerminalReason
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.agent_step_context import AgentStepContext
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.execution.budget.step_usage import (
    build_step_runtime_answer,
    mark_step_usage,
)

if TYPE_CHECKING:
    from intergrax.agents.authoring.patterns.base import CognitiveAgent


@runtime_checkable
class _MessageCarrier(Protocol):
    @property
    def message(self) -> object: ...


def _run_input_from_request(exec_ctx: RuntimeExecutionContext) -> str | dict[str, Any]:
    request = exec_ctx.request
    if request is None:
        return ""
    metadata = request.metadata or {}
    message = metadata.get("message")
    if message:
        return str(message)
    direct_message = request.message if isinstance(request, _MessageCarrier) else None
    if isinstance(direct_message, str) and direct_message.strip():
        return direct_message
    return ""


def build_step_context_from_uaep(
    agent: CognitiveAgent,
    step: AgentStep,
    exec_ctx: RuntimeExecutionContext,
) -> AgentStepContext:
    state_root: dict[str, Any] = {}
    raw_state = exec_ctx.metadata.get(ACP_STATE_KEY)
    if isinstance(raw_state, dict):
        state_root = {ACP_STATE_KEY: dict(raw_state)}
    tenant_id: str
    if exec_ctx.canonical_request_identity is not None:
        raw = exec_ctx.canonical_request_identity.tenant_id
        if raw is None or not str(raw).strip():
            raise ValueError("tenant_id is required for cognitive step context")
        tenant_id = str(raw).strip()
    else:
        from intergrax.runtime.execution.agent_runtime_io import (
            RuntimeRequest,
            canonical_runtime_request_tenant_id,
        )

        if not isinstance(exec_ctx.request, RuntimeRequest):
            raise ValueError("tenant_id is required for cognitive step context")
        tenant_id = canonical_runtime_request_tenant_id(exec_ctx.request)
    return AgentStepContext(
        step_index=step.step_index,
        run_id=exec_ctx.run_id,
        task_id=exec_ctx.task_id,
        tenant_id=tenant_id,
        workspace_id=exec_ctx.workspace_id,
        agent_id=exec_ctx.agent_id,
        contract_id=exec_ctx.contract.id if exec_ctx.contract else exec_ctx.agent_id,
        state_snapshot=state_root,
        metadata={
            AcpRunContextKey.RUN_INPUT: _run_input_from_request(exec_ctx),
            "uaep_exec_ctx": exec_ctx,
            "task_id": exec_ctx.task_id,
        },
    )


def step_output_from_outcome(step: AgentStep, outcome: Any) -> StepOutput:
    if isinstance(outcome.output, dict):
        summary = str(outcome.output.get("summary") or outcome.output.get("answer") or "")
        data = {key: value for key, value in outcome.output.items() if key != "summary"}
    else:
        summary = str(outcome.output or "")
        data = {}
    return StepOutput(step_id=step.step_id, summary=summary, data=data)


def agent_decision_from_outcome(outcome: Any) -> AgentDecision:
    if outcome.next_action == StepNextAction.PAUSE_HITL:
        return AgentDecision(
            type=AgentDecisionType.REQUEST_HUMAN,
            reason=outcome.diagnostics.get("pause_reason", "human_required")
            if outcome.diagnostics
            else "human_required",
        )
    if outcome.next_action == StepNextAction.FAIL:
        return AgentDecision(
            type=AgentDecisionType.FAIL,
            reason=outcome.terminal_reason.value if outcome.terminal_reason else "failed",
        )
    if outcome.next_action == StepNextAction.REPLAN:
        return AgentDecision(
            type=AgentDecisionType.MODIFY_PLAN,
            reason=outcome.terminal_reason.value if outcome.terminal_reason else "replan",
            suggested_plan_delta=outcome.requested_plan_delta(),
        )
    if outcome.is_terminal or outcome.next_action == StepNextAction.CONTINUE:
        if outcome.is_terminal:
            return AgentDecision(
                type=AgentDecisionType.COMPLETE,
                reason=outcome.terminal_reason.value if outcome.terminal_reason else TerminalReason.GOAL_MET.value,
            )
    return AgentDecision(type=AgentDecisionType.CONTINUE, reason="continue")


async def execute_cognitive_step_via_acp(
    agent: CognitiveAgent,
    step: AgentStep,
    exec_ctx: RuntimeExecutionContext,
) -> StepOutput:
    step_ctx = build_step_context_from_uaep(agent, step, exec_ctx)
    usage_mark = mark_step_usage()
    outcome = await agent.on_next_step(step_ctx)
    exec_ctx.metadata[AcpRunContextKey.LAST_OUTCOME] = outcome.model_dump(mode="json")
    acp_blob = extract_acp_state_blob(step_ctx.state_snapshot)
    exec_ctx.metadata[ACP_STATE_KEY] = acp_blob
    step_output = step_output_from_outcome(step, outcome)
    # Typed so UaepExecutor._build_answer accepts it. Usage is this step's ledger difference;
    # when it cannot be measured the stats stay unset (unknown cost, never a fabricated 0.0).
    exec_ctx.metadata["runtime_answer"] = build_step_runtime_answer(
        run_id=exec_ctx.run_id,
        answer=step_output.summary,
        mark=usage_mark,
    )
    return step_output


def decide_after_cognitive_step(
    exec_ctx: RuntimeExecutionContext,
    *,
    default_reason: str = "cognitive step finished",
) -> AgentDecision:
    raw = exec_ctx.metadata.get(AcpRunContextKey.LAST_OUTCOME)
    if raw is None:
        return AgentDecision(type=AgentDecisionType.COMPLETE, reason=default_reason)
    outcome = StepOutcome.model_validate(raw)
    return agent_decision_from_outcome(outcome)
