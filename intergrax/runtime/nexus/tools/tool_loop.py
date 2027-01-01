# © Artur Czarnecki. All rights reserved.

"""Bounded multi-iteration tool loop (TOOL-ENG-6 · TOOL-ENG-22)."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, replace

from pydantic import BaseModel

from intergrax.context.contracts import IterativeToolOutputBlock
from intergrax.contracts.execution_identity import (
    require_active_execution_id,
    require_active_execution_identity,
)
from intergrax.contracts.model_visible_evidence import ModelVisibleEvidenceReference
from intergrax.contracts.runtime_error_code import RuntimeErrorCode
from intergrax.contracts.structured_json_value import StructuredJsonValue
from intergrax.core.plugins.admission import PluginProvenanceAdmission
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.tool_call import LLMToolCall
from intergrax.runtime.agent_governance.errors import ToolGovernanceApprovalRequiredError
from intergrax.runtime.nexus.budget.budget_ticks import (
    enforce_tool_call_budget,
    record_tool_call_and_enforce,
)
from intergrax.runtime.nexus.config_types import ToolInvocationMode
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState, ToolCallTrace
from intergrax.runtime.nexus.errors.declarative_policy_violation_error import (
    DeclarativePolicyHitlRequiredError,
)
from intergrax.runtime.nexus.errors.tool_scope_violation_error import ToolScopeViolationError
from intergrax.runtime.nexus.tools.declarative_policy_hitl_bridge import (
    DeclarativeHitlCandidateStatus,
    DeclarativeHitlGrantCandidateMismatch,
    DeclarativeHitlScopeAssignmentState,
    UniqueDeclarativeHitlCandidate,
    maybe_assign_declarative_hitl_scope,
    raise_hitl_pause_from_tool_invocation,
    resolve_grant_scope_candidate,
    unique_candidate_from_resolution,
)
from intergrax.runtime.nexus.tools.investigation_proof import (
    mint_runtime_observation_evidence_reference,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.mse_governed_continuation_hitl_bridge import (
    raise_mse_governed_continuation_hitl_pause,
)
from intergrax.runtime.nexus.tools.tool_invocation_pattern import (
    ToolInvocationPattern,
    ToolInvocationResult,
    resolve_invocation_pattern,
)
from intergrax.runtime.nexus.tools.tool_planner_protocol import (
    IterativeToolPlannerProtocol,
    ToolPlannerProtocol,
)
from intergrax.runtime.nexus.tools.tool_verify_hooks import (
    ToolResultVerificationDiagV1,
    next_tool_alternative,
    run_post_tool_verify,
)
from intergrax.runtime.nexus.tracing.trace_models import TraceComponent, TraceLevel
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.core.tool_plan import PlannedToolCall
from intergrax.tools.execution_models import (
    ToolEffectCertainty,
    ToolExecutionRequest,
    ToolExecutionResult,
    ToolModelObservation,
)
from intergrax.tools.model_observation_format import format_tool_model_observation_content

_TRACE_OUTPUT_PREVIEW_LIMIT = 400


@dataclass(frozen=True, slots=True)
class PlannedToolCallOutcome:
    """Diagnostic trace plus model-facing observation from one planned invoke."""

    trace: ToolCallTrace
    model_observation: ToolModelObservation


# ``None``: the running loop names no tool filter; an empty set permits nothing.
_PERMITTED_TOOL_IDS: ContextVar[frozenset[str] | None] = ContextVar("permitted_tool_ids", default=None)


@contextmanager
def _permitted_tool_scope(allowed_tool_ids: Sequence[str] | None) -> Iterator[None]:
    """Bound every call of one tool loop to the loop's allow-list; a nested loop states its own."""
    token = _PERMITTED_TOOL_IDS.set(None if allowed_tool_ids is None else frozenset(allowed_tool_ids))
    try:
        yield
    finally:
        _PERMITTED_TOOL_IDS.reset(token)


def _coerce_messages(planner_input: str | list[ChatMessage]) -> list[ChatMessage]:
    if isinstance(planner_input, list):
        return list(planner_input)
    return [ChatMessage(role="user", content=planner_input)]


def _tool_call_openai_dict(tool_call: LLMToolCall) -> dict[str, object]:
    return {
        "id": tool_call.id,
        "type": "function",
        "function": {
            "name": tool_call.name,
            "arguments": tool_call.arguments_json,
        },
    }


def _require_canonical_tool_execution_scope(state: RuntimeState) -> None:
    active_run_id, active_attempt_id = require_active_execution_identity()
    active_execution_id = require_active_execution_id()
    del active_attempt_id, active_execution_id
    if state.run_id != active_run_id:
        raise RuntimeError("tool execution run_id does not match active execution")


def _build_planned_request(
    *,
    state: RuntimeState,
    call: PlannedToolCall,
    index: int,
    idempotency_prefix: str,
) -> ToolExecutionRequest[object]:
    return ToolExecutionRequest(
        run_id=state.run_id,
        step_id=call.step_id or f"tool-{index}",
        tool_id=call.tool_id,
        input=call.input,
        idempotency_key=f"{idempotency_prefix}:{call.tool_id}:{index}",
    )


def _invoke_admitted(
    *,
    state: RuntimeState,
    invoker: RuntimeToolInvoker,
    request: ToolExecutionRequest[BaseModel],
) -> ToolExecutionResult[BaseModel]:
    """One budgeted call through the canonical invoker, with its approval pauses."""
    record_tool_call_and_enforce(state)
    try:
        return invoker.invoke(
            state=state,
            request=request,
            agent_id=state.request.agent_id,
        )
    except DeclarativePolicyHitlRequiredError as exc:
        raise_hitl_pause_from_tool_invocation(
            exc,
            state=state,
            request=request,
            agent_id=state.request.agent_id,
        )
    except ToolGovernanceApprovalRequiredError as exc:
        if exc.governed_continuation_request is not None:
            raise_mse_governed_continuation_hitl_pause(
                exc,
                state=state,
                request=request,
                agent_id=state.request.agent_id,
            )
        raise


_REFUSED_NOT_PERMITTED = "tool_not_permitted"


def _refused_result(*, state: RuntimeState, tool_id: str) -> ToolExecutionResult[BaseModel]:
    """Typed, traced refusal of a call outside the loop's allow-list; the tool never starts."""
    refusal = ToolScopeViolationError(run_id=state.run_id, agent_id=state.request.agent_id, tool_id=tool_id)
    state.trace_event(
        component=TraceComponent.TOOLS,
        step="tool_call_refused",
        message=f"{_REFUSED_NOT_PERMITTED}: {refusal}",
        level=TraceLevel.ERROR,
    )
    return ToolExecutionResult.fail(
        RuntimeErrorCode.PERMISSION_ERROR,
        str(refusal),
        effect_certainty=ToolEffectCertainty.NOT_STARTED,
    )


def _finish_canonical_tool_invocation(
    *,
    state: RuntimeState,
    invoker: RuntimeToolInvoker,
    call: PlannedToolCall,
    request: ToolExecutionRequest[BaseModel],
    index: int,
    idempotency_prefix: str,
    invoke_lock: threading.Lock | None = None,
) -> tuple[ToolExecutionResult[BaseModel], PlannedToolCallOutcome]:
    _require_canonical_tool_execution_scope(state)

    def _record(trace: ToolCallTrace) -> None:
        run_post_tool_verify(state=state, invoker=invoker, trace=trace)
        if invoke_lock is not None:
            with invoke_lock:
                state.tool_traces.append(trace)
                enforce_tool_call_budget(state)
        else:
            state.tool_traces.append(trace)
            enforce_tool_call_budget(state)

    permitted = _PERMITTED_TOOL_IDS.get()
    # Alternatives below come only from the eligible set, so the proposed call is what is checked here.
    if permitted is not None and request.tool_id not in permitted:
        result = _refused_result(state=state, tool_id=request.tool_id)
        trace = _trace_from_result(call, result)
        trace.raw_trace["refused"] = _REFUSED_NOT_PERMITTED
        _record(trace)
        return result, PlannedToolCallOutcome(
            trace=trace,
            model_observation=ToolModelObservation.from_execution_result(result),
        )

    result = _invoke_admitted(state=state, invoker=invoker, request=request)
    trace = _trace_from_result(call, result)
    _record(trace)

    base_key = request.idempotency_key
    base_step = call.step_id or f"tool-{index}"
    attempts: list[dict[str, StructuredJsonValue]] = []
    # Alternatives are bounded by the existing tool iteration limit; each one is admitted and
    # budgeted like any other call.
    while len(attempts) < state.context.config.max_tool_iterations:
        alternative = next_tool_alternative(
            registry=invoker.registry,
            failed_tool_id=call.tool_id,
            arguments=call.input,
            result=result,
            tried_tool_ids=(call.tool_id, *(str(item["tool_id"]) for item in attempts)),
        )
        if alternative is None:
            break
        tool_id, arguments = alternative
        attempts.append({"tool_id": call.tool_id, "reason": trace.error_message})
        state.trace_event(
            component=TraceComponent.TOOLS,
            step="tool_alternative",
            message="Trying a permitted alternative tool.",
            level=TraceLevel.WARNING,
            payload=ToolResultVerificationDiagV1(
                tool_id=call.tool_id,
                verdict="failed",
                reason=trace.error_message,
                alternative_tool_id=tool_id,
            ),
        )
        call = PlannedToolCall(step_id=f"{base_step}-alt{len(attempts)}", tool_id=tool_id, input=arguments)
        request = ToolExecutionRequest(
            run_id=state.run_id,
            step_id=call.step_id,
            tool_id=tool_id,
            input=arguments,
            idempotency_key=f"{base_key}:alt{len(attempts)}:{tool_id}",
        )
        result = _invoke_admitted(state=state, invoker=invoker, request=request)
        trace = _trace_from_result(call, result)
        trace.raw_trace["replaced_attempts"] = list(attempts)
        _record(trace)
    step_id = call.step_id or f"tool-{index}"
    scoped_step = f"{idempotency_prefix}:{step_id}"
    outcome = PlannedToolCallOutcome(
        trace=trace,
        model_observation=_model_observation_with_evidence_reference(
            result,
            contract=invoker.registry.get(call.tool_id).contract,
            tool_id=call.tool_id,
            step_id=scoped_step,
        ),
    )
    return result, outcome


def invoke_prepared_tool_execution_request(
    *,
    state: RuntimeState,
    invoker: RuntimeToolInvoker,
    request: ToolExecutionRequest[BaseModel],
    request_index: int,
    invoke_lock: threading.Lock | None = None,
) -> tuple[ToolExecutionResult[BaseModel], PlannedToolCallOutcome]:
    """
    Canonical invoke for a runtime-built :class:`ToolExecutionRequest`.

    Used by the public invocation-pattern bridge so external plugins observe
    the same budget, policy, and trace minting as shipped patterns.
    """
    call = PlannedToolCall(
        step_id=request.step_id,
        tool_id=request.tool_id,
        input=request.input,
    )
    prepared = maybe_assign_declarative_hitl_scope(
        request,
        state=state,
        assignment_state=None,
        unique_candidate=None,
        request_index=request_index,
    )
    return _finish_canonical_tool_invocation(
        state=state,
        invoker=invoker,
        call=call,
        request=prepared,
        index=request_index,
        idempotency_prefix=state.run_id,
        invoke_lock=invoke_lock,
    )


def _invoke_planned_call(
    *,
    state: RuntimeState,
    invoker: RuntimeToolInvoker,
    call: PlannedToolCall,
    index: int,
    idempotency_prefix: str,
    invoke_lock: threading.Lock | None = None,
    assignment_state: DeclarativeHitlScopeAssignmentState | None = None,
    unique_candidate: UniqueDeclarativeHitlCandidate | None = None,
) -> PlannedToolCallOutcome:
    req = _build_planned_request(
        state=state,
        call=call,
        index=index,
        idempotency_prefix=idempotency_prefix,
    )
    req = maybe_assign_declarative_hitl_scope(
        req,
        state=state,
        assignment_state=assignment_state,
        unique_candidate=unique_candidate,
        request_index=index,
    )
    _, outcome = _finish_canonical_tool_invocation(
        state=state,
        invoker=invoker,
        call=call,
        request=req,
        index=index,
        idempotency_prefix=idempotency_prefix,
        invoke_lock=invoke_lock,
    )
    return outcome


def _model_observation_with_evidence_reference(
    result: ToolExecutionResult[BaseModel],
    *,
    contract: ToolContract,
    tool_id: str,
    step_id: str,
) -> ToolModelObservation:
    """Attach canonical semantic evidence reference when declared on the tool contract."""
    if not result.success or result.output is None:
        return ToolModelObservation.from_execution_result(result)
    semantic_reference = contract.semantic_evidence_reference
    if semantic_reference is not None and semantic_reference.strip():
        return ToolModelObservation.from_execution_result(
            result,
            evidence_reference=semantic_reference.strip(),
        )
    reference = mint_runtime_observation_evidence_reference(
        tool_id=tool_id,
        step_id=step_id,
    )
    return ToolModelObservation.from_execution_result(
        result,
        evidence_reference=reference,
    )


def _trace_from_result(
    call: PlannedToolCall,
    result: ToolExecutionResult[BaseModel],
) -> ToolCallTrace:
    if result.success:
        assert result.output is not None
        output_preview = result.output.model_dump_json()[:_TRACE_OUTPUT_PREVIEW_LIMIT]
        error_msg = None
    else:
        output_preview = None
        assert result.error is not None
        error_msg = result.error.error_message[:_TRACE_OUTPUT_PREVIEW_LIMIT]
    return ToolCallTrace(
        tool_name=call.tool_id,
        arguments=call.input.model_dump(),
        output_preview=output_preview,
        success=result.success,
        error_message=error_msg,
        raw_trace={},
    )


def _call_has_side_effects(invoker: RuntimeToolInvoker, call: PlannedToolCall) -> bool:
    return invoker.registry.get(call.tool_id).contract.side_effects


def planned_tool_call_fingerprint(call: PlannedToolCall) -> str:
    """Deterministic fingerprint from tool_id and validated Pydantic input."""
    payload = call.input.model_dump(mode="json")
    canonical_input = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return f"{call.tool_id}\x1e{canonical_input}"


def validate_round_tool_call_count(state: RuntimeState, planned_count: int) -> None:
    """Reject a planner round atomically before any tool side effects."""
    limit = state.context.config.max_tool_calls_per_round
    if planned_count <= limit:
        return
    raise ValueError(f"Planned tool calls ({planned_count}) exceed max_tool_calls_per_round ({limit})")


def validate_identical_tool_call_repeats(
    calls: Sequence[PlannedToolCall],
    *,
    fingerprint_counts: dict[str, int],
    max_repeats: int | None,
) -> None:
    """
    Reject a round when executing it would exceed ``max_identical_tool_call_repeats``.

    Counts are per (tool_id, validated input) fingerprint within one bounded loop.
    ``max_repeats=2`` allows two executions; the third identical call is rejected
    before invocation.
    """
    if max_repeats is None or not calls:
        return

    pending: dict[str, int] = {}
    sample_tool_id: dict[str, str] = {}
    for call in calls:
        fingerprint = planned_tool_call_fingerprint(call)
        pending[fingerprint] = pending.get(fingerprint, 0) + 1
        sample_tool_id[fingerprint] = call.tool_id

    for fingerprint, delta in pending.items():
        projected = fingerprint_counts.get(fingerprint, 0) + delta
        if projected > max_repeats:
            tool_id = sample_tool_id[fingerprint]
            raise RuntimeError(
                "Identical tool call repeat limit exceeded for "
                f"{tool_id}: projected executions {projected} > "
                f"max_identical_tool_call_repeats ({max_repeats})"
            )


def record_identical_tool_call_fingerprints(
    calls: Sequence[PlannedToolCall],
    fingerprint_counts: dict[str, int],
) -> None:
    for call in calls:
        fingerprint = planned_tool_call_fingerprint(call)
        fingerprint_counts[fingerprint] = fingerprint_counts.get(fingerprint, 0) + 1


def execute_planned_tool_calls(
    *,
    state: RuntimeState,
    invoker: RuntimeToolInvoker,
    calls: Sequence[PlannedToolCall],
    idempotency_prefix: str,
    max_parallel_read_only: int = 1,
) -> list[PlannedToolCallOutcome]:
    if not calls:
        return []
    validate_round_tool_call_count(state, len(calls))
    assignment_state = DeclarativeHitlScopeAssignmentState() if state.declarative_hitl_grant is not None else None
    unique_candidate = None
    if state.declarative_hitl_grant is not None:
        built_requests = [
            _build_planned_request(
                state=state,
                call=call,
                index=index,
                idempotency_prefix=idempotency_prefix,
            )
            for index, call in enumerate(calls)
        ]
        resolution = resolve_grant_scope_candidate(
            built_requests,
            grant=state.declarative_hitl_grant,
            task_id=state.task_id,
        )
        if resolution.status in (
            DeclarativeHitlCandidateStatus.NO_MATCH,
            DeclarativeHitlCandidateStatus.AMBIGUOUS,
        ):
            raise DeclarativeHitlGrantCandidateMismatch(
                status=resolution.status,
                task_id=state.task_id,
            )
        unique_candidate = unique_candidate_from_resolution(resolution)
    invoke_kwargs = {
        "state": state,
        "invoker": invoker,
        "idempotency_prefix": idempotency_prefix,
        "assignment_state": assignment_state,
        "unique_candidate": unique_candidate,
    }
    if max_parallel_read_only <= 1:
        return [
            _invoke_planned_call(
                call=call,
                index=index,
                **invoke_kwargs,
            )
            for index, call in enumerate(calls)
        ]

    # Side effects run alone and in the requested order; only neighbouring read-only calls
    # share a group, so no read overtakes a write listed before it.
    groups: list[list[tuple[int, PlannedToolCall]]] = []
    previous_read_only = False
    for index, call in enumerate(calls):
        read_only = not _call_has_side_effects(invoker, call)
        if read_only and previous_read_only:
            groups[-1].append((index, call))
        else:
            groups.append([(index, call)])
        previous_read_only = read_only

    results: dict[int, PlannedToolCallOutcome] = {}
    invoke_lock = threading.Lock()
    # A refused call (governance, policy, scope, approval) stops every call not yet started.
    refused = threading.Event()

    def _invoke_unless_refused(index: int, call: PlannedToolCall) -> PlannedToolCallOutcome | None:
        if refused.is_set():
            return None
        try:
            return _invoke_planned_call(
                call=call,
                index=index,
                invoke_lock=invoke_lock,
                **invoke_kwargs,
            )
        except BaseException:
            refused.set()
            raise

    for group in groups:
        if len(group) == 1:
            index, call = group[0]
            results[index] = _invoke_planned_call(call=call, index=index, **invoke_kwargs)
            continue
        with ThreadPoolExecutor(max_workers=min(max_parallel_read_only, len(group))) as pool:
            futures = {
                pool.submit(copy_context().run, _invoke_unless_refused, index, call): index for index, call in group
            }
            for future in as_completed(futures):
                outcome = future.result()
                if outcome is not None:
                    results[futures[future]] = outcome

    return [results[index] for index in range(len(calls))]


def append_assistant_tool_call_message(
    messages: list[ChatMessage],
    *,
    assistant_content: str,
    tool_calls: Sequence[LLMToolCall],
) -> None:
    """Append the assistant turn that requested native tool calls (not tool results)."""
    if not tool_calls:
        return
    messages.append(
        ChatMessage(
            role="assistant",
            content=assistant_content,
            tool_calls=[_tool_call_openai_dict(tc) for tc in tool_calls],
        )
    )


def tool_output_blocks_from_native_round(
    tool_calls: Sequence[LLMToolCall],
    planned_calls: Sequence[PlannedToolCall],
    outcomes: Sequence[PlannedToolCallOutcome],
) -> list[IterativeToolOutputBlock]:
    """Build typed tool-output blocks for ``TOOL_OUTPUT_BLOCKS_HANDLE`` collection."""
    blocks: list[IterativeToolOutputBlock] = []
    for tool_call, planned_call, outcome in zip(tool_calls, planned_calls, outcomes, strict=False):
        blocks.append(
            IterativeToolOutputBlock(
                content=format_tool_model_observation_content(outcome.model_observation),
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                step_id=planned_call.step_id,
            )
        )
    return blocks


def append_native_tool_messages(
    messages: list[ChatMessage],
    *,
    assistant_content: str,
    tool_calls: Sequence[LLMToolCall],
    outcomes: Sequence[PlannedToolCallOutcome],
) -> None:
    """Legacy compatibility helper — not used on canonical iterative ReAct paths (UE-9D)."""
    append_assistant_tool_call_message(
        messages,
        assistant_content=assistant_content,
        tool_calls=tool_calls,
    )
    for tool_call, outcome in zip(tool_calls, outcomes, strict=False):
        messages.append(
            ChatMessage(
                role="tool",
                content=format_tool_model_observation_content(outcome.model_observation),
                tool_call_id=tool_call.id,
                name=tool_call.name,
            )
        )


def resolve_tool_invocation_pattern(
    *,
    invocation_mode: ToolInvocationMode | None,
    max_iterations: int,
    pattern: ToolInvocationPattern | None = None,
    entry_point_pattern_id: str | None = None,
    plugin_provenance: PluginProvenanceAdmission | None = None,
    require_plugin_provenance: bool = True,
) -> ToolInvocationPattern:
    return resolve_invocation_pattern(
        mode=invocation_mode,
        max_iterations=max_iterations,
        pattern_override=pattern,
        entry_point_pattern_id=entry_point_pattern_id,
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=require_plugin_provenance,
    )


def run_bounded_tool_loop(
    *,
    state: RuntimeState,
    invoker: RuntimeToolInvoker,
    tool_planner: ToolPlannerProtocol,
    planner_input: str | list[ChatMessage],
    allowed_tool_ids: Sequence[str] | None,
    max_iterations: int,
    invocation_mode: ToolInvocationMode | None = None,
    pattern: ToolInvocationPattern | None = None,
    prior_model_visible_references: Sequence[ModelVisibleEvidenceReference] = (),
) -> ToolInvocationResult:
    """
    Plan → invoke → observe via injected ``ToolInvocationPattern``.

    Single-iteration loops only; multi-round ReAct requires :func:`run_bounded_tool_loop_async`.
    """
    from intergrax.runtime.nexus.context.iterative_bounded_tool_loop_policy import (
        reject_sync_iterative_bounded_tool_loop,
    )

    reject_sync_iterative_bounded_tool_loop(max_iterations)
    resolved = resolve_tool_invocation_pattern(
        invocation_mode=invocation_mode,
        max_iterations=max_iterations,
        pattern=pattern or state.context.config.tool_invocation_pattern,
        entry_point_pattern_id=state.context.config.tool_invocation_pattern_id,
        plugin_provenance=state.context.config.plugin_provenance,
        require_plugin_provenance=state.context.config.require_plugin_provenance,
    )
    from intergrax.runtime.nexus.tools.patterns.bounded_react import BoundedReactPattern

    with _permitted_tool_scope(allowed_tool_ids):
        if isinstance(resolved, BoundedReactPattern):
            result = resolved.execute(
                state=state,
                invoker=invoker,
                planner=tool_planner,
                plan=None,
                allowed_tool_ids=allowed_tool_ids,
                max_iterations=max_iterations,
                planner_input=planner_input,
                prior_model_visible_references=prior_model_visible_references,
            )
        else:
            result = resolved.execute(
                state=state,
                invoker=invoker,
                planner=tool_planner,
                plan=None,
                allowed_tool_ids=allowed_tool_ids,
                max_iterations=max_iterations,
                planner_input=planner_input,
            )
    pattern_id = resolved.pattern_id
    if not result.pattern_id:
        return replace(result, pattern_id=pattern_id)
    return result


async def run_bounded_tool_loop_async(
    *,
    state: RuntimeState,
    invoker: RuntimeToolInvoker,
    tool_planner: ToolPlannerProtocol,
    planner_input: str | list[ChatMessage],
    allowed_tool_ids: Sequence[str] | None,
    max_iterations: int,
    invocation_mode: ToolInvocationMode | None = None,
    pattern: ToolInvocationPattern | None = None,
    prior_model_visible_references: Sequence[ModelVisibleEvidenceReference] = (),
) -> ToolInvocationResult:
    """Async bounded tool loop — canonical multi-round ReAct routes tool feedback through CE."""
    max_iters = max(1, int(max_iterations))
    from intergrax.runtime.nexus.context.iterative_bounded_tool_loop_policy import (
        ContextEngineRequiredForIterativeToolLoopError,
        require_context_engine_for_iterative_bounded_tool_loop,
    )

    require_context_engine_for_iterative_bounded_tool_loop(
        max_iterations=max_iters,
        context_engine=state.context.config.context_engine,
    )
    if max_iters > 1:
        if not isinstance(tool_planner, IterativeToolPlannerProtocol):
            raise TypeError(
                "Bounded iterative tool invocation (max_iterations > 1) requires "
                "a planner implementing IterativeToolPlannerProtocol"
            )
        from intergrax.runtime.nexus.context.iterative_tool_context_assembly import (
            run_ce_bounded_tool_loop,
        )

        with _permitted_tool_scope(allowed_tool_ids):
            return await run_ce_bounded_tool_loop(
                state=state,
                invoker=invoker,
                tool_planner=tool_planner,
                planner_input=planner_input,
                allowed_tool_ids=allowed_tool_ids,
                max_iterations=max_iters,
                prior_model_visible_references=prior_model_visible_references,
            )
    if state.skill_prompt_instructions:
        # Pinned skill instructions are composed by Context Engineering, also for one planner round.
        engine = state.context.config.context_engine
        if engine is None:
            raise ContextEngineRequiredForIterativeToolLoopError(
                "context_engine is required to compose pinned skill prompt instructions"
            )
        from intergrax.runtime.nexus.context.iterative_tool_context_assembly import (
            assemble_iterative_tool_planner_messages,
        )

        planner_input = list(
            await assemble_iterative_tool_planner_messages(
                state,
                engine,
                _coerce_messages(planner_input),
                include_tool_outputs=False,
            )
        )
    return run_bounded_tool_loop(
        state=state,
        invoker=invoker,
        tool_planner=tool_planner,
        planner_input=planner_input,
        allowed_tool_ids=allowed_tool_ids,
        max_iterations=max_iterations,
        invocation_mode=invocation_mode,
        pattern=pattern,
        prior_model_visible_references=prior_model_visible_references,
    )
