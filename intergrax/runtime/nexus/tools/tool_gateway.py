# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""§42.12 tool gateway — ``ToolRequest`` / ``ToolResponse`` facade over ``ToolRuntime``."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from intergrax.contracts.autonomy_human_requirement import AutonomyHumanRequirement
from intergrax.contracts.tool_request import ToolRequest, ToolResponse, ToolResponseStatus
from intergrax.runtime.hooks.tool_hooks import run_tool_call_hooks, tool_hook_context
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline
from intergrax.runtime.nexus.tools.catalog_dispatch import (
    invoke_catalog_tool_request,
    is_registered_catalog_tool,
    resolve_tool_registry,
)
from intergrax.runtime.nexus.tools.tool_access_policy import ToolAccessPolicy
from intergrax.runtime.nexus.tools.tool_runtime import (
    ToolInvocationPlan,
    ToolRuntime,
    tool_invocation_plan_from_capability_payload,
)
from intergrax.tools.invocation_wiring import ToolInvocationContext
from intergrax.tools.unified.constants import RAG_RETRIEVE_TOOL_ID, WEBSEARCH_QUERY_TOOL_ID

if TYPE_CHECKING:
    from intergrax.runtime.nexus.engine.runtime_state import RuntimeState


def _with_deterministic_request_id(request: ToolRequest, request_id: str | None) -> ToolRequest:
    """Autonomy path only: a caller that did not pick a request id gets the derived stable one.

    The pause and the resume run the same step, so they must produce the same request identity
    (and so the same idempotency key); an explicit caller-chosen id is never overridden.
    """
    if request_id is None or "request_id" in request.model_fields_set:
        return request
    return request.model_copy(update={"request_id": request_id})


@runtime_checkable
class AutonomyHumanRequiredCapableInvoker(Protocol):
    """Invoker that composes the canonical MSE HITL pause for an autonomy ASK."""

    def can_honor_autonomy_human_required(self, *, tool_id: str) -> bool: ...


NEXUS_CAPABILITY_PLAN = "nexus.capability_plan"
NEXUS_RAG = "nexus.rag"
NEXUS_WEBSEARCH = "nexus.websearch"
NEXUS_TOOLS = "nexus.tools"

_KNOWN_CAPABILITY_TOOLS = frozenset(
    {NEXUS_CAPABILITY_PLAN, NEXUS_RAG, NEXUS_WEBSEARCH, NEXUS_TOOLS, "rag", "websearch", "tools"}
)


class RuntimeToolGateway:
    """
    Tier-1 tool gateway (§42.12).

    Agents MUST invoke capabilities through ``ToolRequest`` — not direct Nexus step imports.
    """

    def __init__(
        self,
        *,
        state: RuntimeState,
        allowed_tools: Sequence[str] | None = None,
        trace_step: str = "ToolGateway",
        middleware: MiddlewarePipeline | None = None,
    ) -> None:
        self._state = state
        self._allowed_tools = list(allowed_tools) if allowed_tools is not None else None
        self._trace_step = trace_step
        self._middleware = middleware

    @classmethod
    def for_state(
        cls,
        state: RuntimeState,
        *,
        allowed_tools: Sequence[str] | None = None,
        trace_step: str = "ToolGateway",
        middleware: MiddlewarePipeline | None = None,
    ) -> RuntimeToolGateway:
        return cls(
            state=state,
            allowed_tools=allowed_tools,
            trace_step=trace_step,
            middleware=middleware,
        )

    async def invoke(
        self,
        request: ToolRequest,
        *,
        invocation_context: ToolInvocationContext | None = None,
        deterministic_request_id: str | None = None,
    ) -> ToolResponse:
        hook_ctx = tool_hook_context(self._state, request, step_id=self._trace_step)
        return await run_tool_call_hooks(
            self._middleware,
            hook_ctx,
            request,
            invoke=lambda: self._invoke_inner(request, invocation_context=invocation_context),
            invoke_with_autonomy_human_required=lambda requirement: self._invoke_inner(
                _with_deterministic_request_id(request, deterministic_request_id),
                invocation_context=invocation_context,
                autonomy_human_required=requirement,
            ),
            can_honor_autonomy_human_required=lambda requirement: self._can_honor_autonomy_human_required(
                request,
                requirement,
            ),
        )

    def _can_honor_autonomy_human_required(
        self,
        request: ToolRequest,
        requirement: AutonomyHumanRequirement,
    ) -> bool:
        """Only a registered catalog tool whose invoker composes the canonical MSE HITL pause."""
        if requirement.tool_id != request.tool_name or request.tool_name in _KNOWN_CAPABILITY_TOOLS:
            return False
        if not ToolAccessPolicy.is_tool_allowed(
            request.tool_name,
            self._allowed_tools,
            fail_closed=self._state.context.config.tool_access_fail_closed,
            declared_tool_ids=self._state.context.config.declared_tool_ids,
        ):
            return False
        invoker = self._state.context.config.tool_invoker
        registry = resolve_tool_registry(invoker)
        if invoker is None or registry is None or not is_registered_catalog_tool(registry, request.tool_name):
            return False
        if not isinstance(invoker, AutonomyHumanRequiredCapableInvoker):
            return False
        return invoker.can_honor_autonomy_human_required(tool_id=request.tool_name)

    async def _invoke_inner(
        self,
        request: ToolRequest,
        *,
        invocation_context: ToolInvocationContext | None = None,
        autonomy_human_required: AutonomyHumanRequirement | None = None,
    ) -> ToolResponse:
        started = time.perf_counter()
        if request.tool_name not in _KNOWN_CAPABILITY_TOOLS:
            cfg = self._state.context.config
            # PLG-07: the gateway honours the same fail-closed posture as ToolRuntime.invoke.
            if not ToolAccessPolicy.is_tool_allowed(
                request.tool_name,
                self._allowed_tools,
                fail_closed=cfg.tool_access_fail_closed,
                declared_tool_ids=cfg.declared_tool_ids,
            ):
                return ToolResponse(
                    request_id=request.request_id,
                    status=ToolResponseStatus.DENIED,
                    error=f"tool_not_allowed:{request.tool_name}",
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )
            registry = resolve_tool_registry(self._state.context.config.tool_invoker)
            if registry is not None and is_registered_catalog_tool(registry, request.tool_name):
                return invoke_catalog_tool_request(
                    state=self._state,
                    request=request,
                    trace_step=self._trace_step,
                    invocation_context=invocation_context,
                    autonomy_human_required=autonomy_human_required,
                )
            return ToolResponse(
                request_id=request.request_id,
                status=ToolResponseStatus.FAILED,
                error=f"unknown_capability_tool:{request.tool_name}",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        plan = self._plan_from_request(request)
        try:
            result = await ToolRuntime.invoke(
                state=self._state,
                plan=plan,
                trace_step=self._trace_step,
                allowed_tools=self._allowed_tools,
            )
        except Exception as exc:
            from intergrax.runtime.nexus.tools.declarative_policy_hitl_bridge import (
                DeclarativePolicyHitlPauseRequired,
            )
            from intergrax.runtime.nexus.tools.mse_governed_continuation_hitl_bridge import (
                GovernedContinuationHitlPauseRequired,
            )

            if isinstance(
                exc,
                (DeclarativePolicyHitlPauseRequired, GovernedContinuationHitlPauseRequired),
            ):
                raise
            return ToolResponse(
                request_id=request.request_id,
                status=ToolResponseStatus.FAILED,
                error=str(exc),
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        duration_ms = int((time.perf_counter() - started) * 1000)
        return ToolResponse(
            request_id=request.request_id,
            status=ToolResponseStatus.SUCCESS,
            output={
                "used_rag": result.used_rag,
                "used_websearch": result.used_websearch,
                "used_tools": result.used_tools,
                "tool_trace_count": result.tool_trace_count,
            },
            duration_ms=duration_ms,
            trace_ref=self._state.run_id or "",
        )

    @staticmethod
    def _plan_from_request(request: ToolRequest) -> ToolInvocationPlan:
        name = request.tool_name
        payload = request.input

        if name in {NEXUS_CAPABILITY_PLAN, "capability_plan"}:
            return tool_invocation_plan_from_capability_payload(payload)
        if name in {NEXUS_RAG, "rag", RAG_RETRIEVE_TOOL_ID}:
            return ToolInvocationPlan.from_tool_ids([RAG_RETRIEVE_TOOL_ID])
        if name in {NEXUS_WEBSEARCH, "websearch", WEBSEARCH_QUERY_TOOL_ID}:
            return ToolInvocationPlan.from_tool_ids([WEBSEARCH_QUERY_TOOL_ID])
        if name in {NEXUS_TOOLS, "tools"}:
            return ToolInvocationPlan.from_tool_ids([], use_tools=True)
        return ToolInvocationPlan()
