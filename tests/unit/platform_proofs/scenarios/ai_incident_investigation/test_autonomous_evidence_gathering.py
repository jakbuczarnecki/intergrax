# © Artur Czarnecki. All rights reserved.

"""APP-2A autonomous evidence gathering and decision observability tests."""

from __future__ import annotations

import inspect
import json

import intergrax.contracts.execution_identity as execution_identity
import pytest
from intergrax.contracts.agent_step import AgentStep
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.llm_adapters.contracts.tool_call import LLMToolCall
from intergrax.runtime.execution.active_execution_budget import bind_root_execution_budget
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.governance.active_execution_authority import bind_active_execution_authority
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from intergrax.runtime.nexus.responses.response_schema import RuntimeRequest
from intergrax.runtime.nexus.tools.tool_invoker_protocol import ToolInvokerProtocol
from intergrax.runtime.nexus.tracing.trace_models import TraceComponent
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from platform_proofs.scenarios.ai_incident_investigation.application.evidence_gathering import (
    _tools_for_critic_feedback,
    gather_incident_evidence,
)
from platform_proofs.scenarios.ai_incident_investigation.application.incident_scope import (
    IncidentScope,
    IncidentScopeViolationError,
)
from platform_proofs.scenarios.ai_incident_investigation.application.investigator_agent import (
    INVESTIGATOR_AGENT_ID,
)
from platform_proofs.scenarios.ai_incident_investigation.application.observability import (
    IncidentPlannerDecisionDiagV1,
)
from platform_proofs.scenarios.ai_incident_investigation.application.scenario import (
    OUTCOME_RESOLVED,
    STANDALONE_SCENARIO_TENANT_ID,
    execute_resolved_skeleton,
)
from platform_proofs.scenarios.ai_incident_investigation.application.scenario_contract import (
    COMPARISON_EVIDENCE_ID,
    COMPLETION_UNRESOLVED,
    STAFFING_ATTENDANCE_EVIDENCE_ID,
    TELEMETRY_EVIDENCE_ID,
    WORKLOAD_EVIDENCE_ID,
)
from platform_proofs.scenarios.ai_incident_investigation.application.tools import (
    TOOL_COMPARISON_READ,
    TOOL_STAFFING_ATTENDANCE_READ,
    TOOL_STAFFING_SCHEDULE_READ,
    TOOL_TELEMETRY_READ,
    TOOL_THROUGHPUT_READ,
    TOOL_WORKLOAD_READ,
)
from platform_proofs.scenarios.ai_incident_investigation.application.validation import (
    UNSUPPORTED_INFERENCE_ERROR,
)
from platform_proofs.scenarios.ai_incident_investigation.fixtures.runtime_bundle import (
    build_runtime_bundle,
)
from pydantic import BaseModel
from tests.unit.platform_proofs.scenarios.ai_incident_investigation.planner_doubles import (
    ScriptedIncidentInvestigationLLM,
)

pytestmark = pytest.mark.unit


def _replace_atomic_round_action(
    response: LLMAdapterResponse,
    *,
    tool_id: str,
    arguments: dict[str, str],
) -> LLMAdapterResponse:
    if not response.tool_calls:
        return response
    original = response.tool_calls[0]
    payload = json.loads(original.arguments_json)
    payload["actions"] = [{"tool_id": tool_id, "arguments": arguments}]
    return LLMAdapterResponse(
        content=response.content,
        tool_calls=(
            LLMToolCall(
                id=original.id,
                name=original.name,
                arguments_json=json.dumps(payload),
            ),
        ),
    )


class _SentinelCanonicalInvoker:
    """Test double proving evidence gathering delegates to config.tool_invoker."""

    def __init__(self, *, inner: ToolInvokerProtocol, registry: ToolRegistry) -> None:
        self._inner = inner
        self._registry = registry
        self.invoke_count = 0

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    def invoke(
        self,
        *,
        state: object,
        agent_id: str,
        request: ToolExecutionRequest[BaseModel],
    ) -> object:
        self.invoke_count += 1
        return self._inner.invoke(state=state, agent_id=agent_id, request=request)


class _MarkedDecoratorInvoker:
    """Decorator sentinel proving IncidentScope wrapper does not unwrap canonical invoker."""

    marker_id = "incident-canonical-decorator-sentinel"

    def __init__(self, inner: ToolInvokerProtocol) -> None:
        self._inner = inner
        self.wrapped_invocations = 0

    @property
    def registry(self) -> ToolRegistry:
        return self._inner.registry

    def invoke(
        self,
        *,
        state: object,
        agent_id: str,
        request: ToolExecutionRequest[BaseModel],
    ) -> object:
        self.wrapped_invocations += 1
        return self._inner.invoke(state=state, agent_id=agent_id, request=request)


def _build_runtime_state(bundle) -> tuple[RuntimeState, execution_identity.ExecutionId]:
    request = RuntimeRequest(
        agent_id=INVESTIGATOR_AGENT_ID,
        user_id="u",
        session_id="s",
        tenant_id=STANDALONE_SCENARIO_TENANT_ID,
        task_id=execution_identity.mint_task_id(),
        run_id=execution_identity.mint_run_id(),
        message="investigate",
    )
    ctx = bundle.investigator.build_context(request)
    execution_id = execution_identity.mint_execution_id()
    attempt_id = execution_identity.mint_attempt_id()
    execution_identity.bind_active_execution_identity(
        run_id=request.run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
    )
    bind_active_execution_authority(ParentExecutionAuthority.unrestricted_root())
    bind_root_execution_budget(
        execution_id=execution_id,
        ledger=create_execution_budget_ledger(None),
    )
    return RuntimeState(context=ctx, request=request, run_id=request.run_id), execution_id


def test_incident_scope_rejects_out_of_scope_line() -> None:
    scope = IncidentScope.from_operational_defaults(station_id="complex_assembly_station")
    with pytest.raises(IncidentScopeViolationError, match="line_id_out_of_scope"):
        scope.validate_tool_input(
            TOOL_WORKLOAD_READ,
            {"line_id": "line_z", "window": scope.incident_window},
        )


def test_planner_decision_payload_schema_and_redaction() -> None:
    payload = IncidentPlannerDecisionDiagV1(
        round_index=1,
        investigation_phase="initial",
        objective="gather workload evidence",
        selected_tool_ids=(TOOL_WORKLOAD_READ,),
        evidence_basis_tool_call_ids=(),
        evidence_basis_evidence_ids=(),
        incident_line_id="line4",
        incident_station_id="complex_assembly_station",
    )
    assert payload.schema_id() == "incident.planner_decision.v1"
    redacted = payload.redact()
    assert redacted.objective == "[REDACTED]"
    assert redacted.selected_tool_ids == (TOOL_WORKLOAD_READ,)


@pytest.mark.asyncio
async def test_alternative_tool_order_executes_planner_selected_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alt_order = (
        TOOL_COMPARISON_READ,
        TOOL_WORKLOAD_READ,
        TOOL_THROUGHPUT_READ,
        TOOL_TELEMETRY_READ,
        TOOL_STAFFING_ATTENDANCE_READ,
        TOOL_STAFFING_SCHEDULE_READ,
    )

    def _alt_order_llm():
        return ScriptedIncidentInvestigationLLM(
            initial_sequence=alt_order[:3],
            revision_sequence=alt_order,
        )

    monkeypatch.setattr(
        "platform_proofs.scenarios.ai_incident_investigation.application.runtime_composition.resolve_llm_adapter",
        lambda *_args, **_kwargs: _alt_order_llm(),
    )
    monkeypatch.setattr(
        "intergrax.applications._shared.llm_resolver.resolve_llm_adapter",
        lambda *_args, **_kwargs: _alt_order_llm(),
    )
    bundle = build_runtime_bundle()
    result = await execute_resolved_skeleton(bundle)
    assert result.outcome == OUTCOME_RESOLVED
    assert result.revision_used_tools
    evidence_ids = {str(node.get("evidence_id")) for node in result.evidence_nodes if node.get("evidence_id")}
    assert str(COMPARISON_EVIDENCE_ID) in evidence_ids
    assert str(STAFFING_ATTENDANCE_EVIDENCE_ID) in evidence_ids
    assert str(TELEMETRY_EVIDENCE_ID) in evidence_ids

    RuntimeRequest(
        agent_id=INVESTIGATOR_AGENT_ID,
        user_id="u",
        session_id="s",
        tenant_id=STANDALONE_SCENARIO_TENANT_ID,
        task_id=execution_identity.mint_task_id(),
        run_id=execution_identity.mint_run_id(),
        message="investigate",
        metadata={"critic_feedback": ["revise"]},
    )
    bundle = build_runtime_bundle()
    state, _ = _build_runtime_state(bundle)
    gathering = await gather_incident_evidence(
        runtime_state=state,
        registry=bundle.registry,
        scope=IncidentScope.from_operational_defaults(station_id=bundle.operational_data.station_id),
        is_revision=True,
        critic_feedback=[UNSUPPORTED_INFERENCE_ERROR],
        prior_evidence=[{"evidence_id": str(WORKLOAD_EVIDENCE_ID), "payload": {}}],
    )
    assert {TOOL_COMPARISON_READ, TOOL_TELEMETRY_READ}.issubset(set(gathering.tool_execution_order))


@pytest.mark.asyncio
async def test_observability_correlates_decision_trace_tool_trace_and_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _adaptive_llm():
        return ScriptedIncidentInvestigationLLM(
            initial_sequence=(TOOL_COMPARISON_READ, TOOL_TELEMETRY_READ),
        )

    monkeypatch.setattr(
        "platform_proofs.scenarios.ai_incident_investigation.application.runtime_composition.resolve_llm_adapter",
        lambda *_args, **_kwargs: _adaptive_llm(),
    )
    monkeypatch.setattr(
        "intergrax.applications._shared.llm_resolver.resolve_llm_adapter",
        lambda *_args, **_kwargs: _adaptive_llm(),
    )
    bundle = build_runtime_bundle()
    state, _ = _build_runtime_state(bundle)
    gathering = await gather_incident_evidence(
        runtime_state=state,
        registry=bundle.registry,
        scope=IncidentScope.from_operational_defaults(station_id=bundle.operational_data.station_id),
        is_revision=False,
    )
    planner_events = [
        event
        for event in state.trace_events
        if event.component is TraceComponent.PLANNER and event.step == "incident_planner_decision"
    ]
    assert len(planner_events) >= 2
    first = planner_events[0].payload
    assert isinstance(first, IncidentPlannerDecisionDiagV1)
    assert first.selected_tool_ids
    assert first.objective
    assert state.tool_traces[0].tool_name == first.selected_tool_ids[0]
    created_id = gathering.evidence_nodes[0]["evidence_id"]
    assert created_id
    second = planner_events[1].payload
    assert isinstance(second, IncidentPlannerDecisionDiagV1)
    if second.evidence_basis_evidence_ids:
        assert created_id in second.evidence_basis_evidence_ids or second.round_index > 1


def test_canonical_investigator_has_no_hardcoded_three_plus_three_sequence() -> None:
    from platform_proofs.scenarios.ai_incident_investigation.application import investigator_agent as mod

    source = inspect.getsource(mod.IncidentInvestigatorAgent.run_step)
    assert "TOOL_WORKLOAD_READ" not in source
    assert "TOOL_THROUGHPUT_READ" not in source
    assert "default_line_window_input" not in source
    assert "gather_incident_evidence(" in source


@pytest.mark.asyncio
async def test_scope_violation_emits_diagnostic_without_unresolved_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _OutOfScopeLLM(ScriptedIncidentInvestigationLLM):
        def generate_with_tools(self, messages, tools_schema, **kwargs):  # type: ignore[no-untyped-def]
            response = super().generate_with_tools(messages, tools_schema, **kwargs)
            return _replace_atomic_round_action(
                response,
                tool_id=TOOL_COMPARISON_READ,
                arguments={
                    "reference_line_id": "line_z",
                    "comparison_line_id": "line3",
                    "window": "comparison_window",
                },
            )

    def _out_of_scope_llm():
        return _OutOfScopeLLM(initial_sequence=(TOOL_COMPARISON_READ,))

    monkeypatch.setattr(
        "platform_proofs.scenarios.ai_incident_investigation.application.runtime_composition.resolve_llm_adapter",
        lambda *_args, **_kwargs: _out_of_scope_llm(),
    )
    monkeypatch.setattr(
        "intergrax.applications._shared.llm_resolver.resolve_llm_adapter",
        lambda *_args, **_kwargs: _out_of_scope_llm(),
    )
    bundle = build_runtime_bundle()
    state, execution_id = _build_runtime_state(bundle)
    bound = execution_identity.peek_active_execution_identity()
    assert bound is not None
    run_id, attempt_id = bound
    step = AgentStep(
        step_id="investigate",
        step_name="investigate",
        step_index=0,
        trace_label="incident_investigation.investigate",
        allowed_tools=[],
    )
    exec_ctx = RuntimeExecutionContext(
        task_id=state.request.task_id,
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
        agent_id=INVESTIGATOR_AGENT_ID,
        request=state.request,
        metadata={"runtime_state": state},
    )
    output = await bundle.investigator.run_step(step, exec_ctx)
    assert any(event.step == "incident_scope_rejection" for event in state.trace_events)
    domain_payload = output.data["domain_summary"]
    assert domain_payload["completion_mode"] != COMPLETION_UNRESOLVED


async def test_gather_incident_evidence_requires_runtime_config_tool_invoker() -> None:
    bundle = build_runtime_bundle()
    state, _ = _build_runtime_state(bundle)
    state.context.config.tool_invoker = None
    with pytest.raises(RuntimeError, match="incident_runtime_tool_invoker_missing"):
        await gather_incident_evidence(
            runtime_state=state,
            registry=bundle.registry,
            scope=IncidentScope.from_operational_defaults(station_id=bundle.operational_data.station_id),
            is_revision=False,
        )


async def test_gather_incident_evidence_delegates_to_runtime_config_tool_invoker() -> None:
    bundle = build_runtime_bundle()
    state, _ = _build_runtime_state(bundle)
    canonical = state.context.config.tool_invoker
    assert canonical is not None
    sentinel = _SentinelCanonicalInvoker(inner=canonical, registry=bundle.registry)
    state.context.config.tool_invoker = sentinel

    gathering = await gather_incident_evidence(
        runtime_state=state,
        registry=bundle.registry,
        scope=IncidentScope.from_operational_defaults(station_id=bundle.operational_data.station_id),
        is_revision=False,
    )

    assert sentinel.invoke_count == gathering.tool_invocations
    assert sentinel.invoke_count > 0


async def test_incident_scoped_invoker_preserves_decorated_canonical_invoker() -> None:
    bundle = build_runtime_bundle()
    state, _ = _build_runtime_state(bundle)
    canonical = state.context.config.tool_invoker
    assert canonical is not None
    decorated = _MarkedDecoratorInvoker(canonical)
    state.context.config.tool_invoker = decorated

    gathering = await gather_incident_evidence(
        runtime_state=state,
        registry=bundle.registry,
        scope=IncidentScope.from_operational_defaults(station_id=bundle.operational_data.station_id),
        is_revision=False,
    )

    assert decorated.wrapped_invocations == gathering.tool_invocations
    assert decorated.wrapped_invocations > 0


async def test_scope_rejection_does_not_invoke_canonical_tool_invoker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _OutOfScopeLLM(ScriptedIncidentInvestigationLLM):
        def generate_with_tools(self, messages, tools_schema, **kwargs):  # type: ignore[no-untyped-def]
            response = super().generate_with_tools(messages, tools_schema, **kwargs)
            return _replace_atomic_round_action(
                response,
                tool_id=TOOL_COMPARISON_READ,
                arguments={
                    "reference_line_id": "line_z",
                    "comparison_line_id": "line3",
                    "window": "comparison_window",
                },
            )

    def _out_of_scope_llm():
        return _OutOfScopeLLM(initial_sequence=(TOOL_COMPARISON_READ,))

    monkeypatch.setattr(
        "platform_proofs.scenarios.ai_incident_investigation.application.runtime_composition.resolve_llm_adapter",
        lambda *_args, **_kwargs: _out_of_scope_llm(),
    )
    monkeypatch.setattr(
        "intergrax.applications._shared.llm_resolver.resolve_llm_adapter",
        lambda *_args, **_kwargs: _out_of_scope_llm(),
    )
    bundle = build_runtime_bundle()
    state, _ = _build_runtime_state(bundle)
    canonical = state.context.config.tool_invoker
    assert canonical is not None
    sentinel = _SentinelCanonicalInvoker(inner=canonical, registry=bundle.registry)
    state.context.config.tool_invoker = sentinel

    gathering = await gather_incident_evidence(
        runtime_state=state,
        registry=bundle.registry,
        scope=IncidentScope.from_operational_defaults(station_id=bundle.operational_data.station_id),
        is_revision=False,
    )

    assert sentinel.invoke_count == 3
    assert any(event.step == "incident_scope_rejection" for event in state.trace_events)
    assert gathering.tool_invocations >= 3


def test_tools_for_critic_feedback_maps_missing_comparison_to_comparison_read() -> None:
    tools = _tools_for_critic_feedback(
        ["unsupported_inference:missing_comparison_evidence"],
    )
    assert TOOL_COMPARISON_READ in tools


def test_tools_for_critic_feedback_maps_unsupported_inference_to_follow_up_tools() -> None:
    tools = _tools_for_critic_feedback([UNSUPPORTED_INFERENCE_ERROR])
    assert TOOL_COMPARISON_READ in tools
    assert TOOL_TELEMETRY_READ in tools


def test_evidence_gathering_has_no_local_runtime_tool_invoker_construction() -> None:
    from platform_proofs.scenarios.ai_incident_investigation.application import evidence_gathering as mod

    source = inspect.getsource(mod)
    assert "RegistryToolExecutor(" not in source
    assert "RuntimeToolInvoker(" not in source
