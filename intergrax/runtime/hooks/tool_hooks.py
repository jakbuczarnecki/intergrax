# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Tool-call hook helpers (§42.20, Appendix B.06)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from intergrax.contracts.autonomy_human_requirement import AutonomyHumanRequirement
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.middleware_hook_semantics import (
    MiddlewareExecutionSubjectFacet,
    ToolCallHookPayload,
)
from intergrax.contracts.tool_request import ToolRequest, ToolResponse, ToolResponseStatus
from intergrax.runtime.hooks.hook_context import HookAction, HookContext
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.hooks.middleware_context_builders import normalize_tool_arguments
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline

if TYPE_CHECKING:
    from intergrax.runtime.execution.runtime_state import RuntimeState

ToolInvokeFn = Callable[[], Awaitable[ToolResponse]]
AutonomyHumanRequiredInvokeFn = Callable[[AutonomyHumanRequirement], Awaitable[ToolResponse]]


def tool_hook_context(
    state: RuntimeState,
    request: ToolRequest,
    *,
    step_id: str | None = None,
) -> HookContext:
    runtime_state = {
        "tool_id": request.tool_name,
        "tool_name": request.tool_name,
        "request_id": request.request_id,
        "arguments": request.input if isinstance(request.input, dict) else {},
        "capability_ids": [],
        "allowed_tool_ids": [],
        "agent_risk_level": request.risk_level.value,
    }
    return HookContext(
        task_id=state.task_id,
        run_id=state.run_id,
        step_id=step_id,
        phase=ExecutionPhase.STEP_EXECUTION,
        subject=MiddlewareExecutionSubjectFacet(
            tenant_id=state.tenant_id,
            resource_tenant_id=state.tenant_id,
        ),
        payload=ToolCallHookPayload(
            tool_id=request.tool_name,
            tool_name=request.tool_name,
            request_id=request.request_id,
            arguments=normalize_tool_arguments(runtime_state["arguments"]),
            agent_risk_level=request.risk_level,
        ),
        runtime_state=runtime_state,
    )


def denied_tool_response(request: ToolRequest, *, reason: str) -> ToolResponse:
    return ToolResponse(
        request_id=request.request_id,
        status=ToolResponseStatus.DENIED,
        error=reason,
        duration_ms=0,
    )


async def run_tool_call_hooks(
    middleware: MiddlewarePipeline | None,
    ctx: HookContext,
    request: ToolRequest,
    *,
    invoke: ToolInvokeFn,
    invoke_with_autonomy_human_required: AutonomyHumanRequiredInvokeFn | None = None,
    can_honor_autonomy_human_required: Callable[[AutonomyHumanRequirement], bool] | None = None,
) -> ToolResponse:
    """Run BEFORE/AFTER_TOOL_CALL around ``invoke``.

    A BLOCK that carries an ``AutonomyHumanRequirement`` is turned into the canonical governed
    pause only when the caller supplies ``invoke_with_autonomy_human_required`` and
    ``can_honor_autonomy_human_required`` accepts it. Otherwise it is the refusal it always was.
    """
    if middleware is None:
        return await invoke()

    before = await middleware.run_before(HookPoint.BEFORE_TOOL_CALL, ctx)
    if before.action == HookAction.BLOCK:
        requirement = before.autonomy_human_required
        if (
            requirement is None
            or invoke_with_autonomy_human_required is None
            or can_honor_autonomy_human_required is None
            or not can_honor_autonomy_human_required(requirement)
        ):
            return denied_tool_response(
                request,
                reason=before.reason or "tool_call_blocked_by_hook",
            )
        try:
            return await invoke_with_autonomy_human_required(requirement)
        finally:
            await middleware.run_after(HookPoint.AFTER_TOOL_CALL, ctx)

    try:
        return await invoke()
    finally:
        await middleware.run_after(HookPoint.AFTER_TOOL_CALL, ctx)
