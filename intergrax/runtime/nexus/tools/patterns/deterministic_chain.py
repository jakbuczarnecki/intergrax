# © Artur Czarnecki. All rights reserved.

"""Deterministic tool chain invocation pattern (TOOL-ENG-20)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from intergrax.llm.messages import ChatMessage
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState, ToolCallTrace
from intergrax.runtime.nexus.errors.tool_scope_violation_error import ToolScopeViolationError
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.tool_chain_mapper import (
    build_chain_step_input,
    step_dependencies,
    validate_chain,
)
from intergrax.runtime.nexus.tools.tool_invocation_aggregate import ToolInvocationAggregate
from intergrax.runtime.nexus.tools.tool_invocation_pattern import ToolInvocationResult
from intergrax.runtime.nexus.tools.tool_loop import (
    invoke_prepared_tool_execution_request,
    validate_round_tool_call_count,
)
from intergrax.runtime.nexus.tools.tool_planner_protocol import ToolPlannerProtocol
from intergrax.runtime.nexus.tools.tool_verify_hooks import eligible_tool_alternatives
from intergrax.tools.core.tool_plan import ToolCallPlan
from intergrax.tools.execution_models import ToolExecutionRequest


class DeterministicChainPattern:
    """Execute ``ToolChainSpec`` steps sequentially with explicit field mapping."""

    @property
    def pattern_id(self) -> str:
        return "deterministic_chain"

    def execute(
        self,
        *,
        state: RuntimeState,
        invoker: RuntimeToolInvoker,
        planner: ToolPlannerProtocol,
        plan: ToolCallPlan | None,
        allowed_tool_ids: Sequence[str] | None,
        max_iterations: int,
        planner_input: str | list[ChatMessage],
    ) -> ToolInvocationResult:
        _ = planner, plan, max_iterations, planner_input
        chain = state.context.config.tool_chain_spec
        if chain is None or not chain.steps:
            return ToolInvocationResult(stop_reason="empty_tool_calls")

        user_query = state.request.message or ""
        # Everything that can be refused without output from a step is refused before the first one.
        validate_round_tool_call_count(state, len(chain.steps))
        if allowed_tool_ids is not None:
            for step in chain.steps:
                if step.tool_id not in allowed_tool_ids:
                    raise ToolScopeViolationError(
                        run_id=state.run_id,
                        agent_id=state.request.agent_id,
                        tool_id=step.tool_id,
                    )
        validate_chain(chain, registry=invoker.registry, user_query=user_query)

        prior_outputs: list[BaseModel] = []
        traces: list[ToolCallTrace] = []

        for index, step in enumerate(chain.steps):
            step_input = build_chain_step_input(
                step,
                contract=invoker.registry.get(step.tool_id).contract,
                user_query=user_query,
                prior_outputs=prior_outputs,
            )
            req = ToolExecutionRequest(
                run_id=state.run_id,
                step_id=step.step_id or f"chain-{index}",
                tool_id=step.tool_id,
                input=step_input,
                idempotency_key=f"{state.run_id}:chain:{index}:{step.tool_id}",
            )
            # A later step reads this tool's declared output, so no other tool may stand in.
            with eligible_tool_alternatives(()):
                result, outcome = invoke_prepared_tool_execution_request(
                    state=state,
                    invoker=invoker,
                    request=req,
                    request_index=index,
                )
            outcome.trace.raw_trace["depends_on"] = list(step_dependencies(step))
            traces.append(outcome.trace)
            if not result.success:
                break
            prior_outputs.append(result.output)

        if not traces:
            return ToolInvocationResult(stop_reason="empty_tool_calls")

        aggregate = ToolInvocationAggregate.from_traces(traces)
        return ToolInvocationResult(
            tool_traces=traces,
            loop_iterations=1,
            stop_reason="legacy_single_pass" if all(t.success for t in traces) else "empty_tool_calls",
            aggregate=aggregate,
        )
