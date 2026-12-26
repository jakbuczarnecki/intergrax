# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Canon §42.23.1 payload families + OBS-BUS extension schemas."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from intergrax.contracts.application_observability_attributes import (
    ObservabilityAttributeValue,
    coerce_observability_attribute_mapping,
)
from intergrax.contracts.execution_failure_evidence import ExecutionFailureKind
from intergrax.contracts.execution_identity import ExecutionId, validate_execution_id
from intergrax.contracts.external_operations.failure import ExternalOperationFailureKind
from intergrax.runtime.context_lifecycle.contracts import ModelCallExecutionScope
from intergrax.runtime.events.payloads.base import RuntimeEventPayload


class DecisionPayloadV1(RuntimeEventPayload):
    schema_id = "decision.v1"

    decision_type: str
    reason: str
    severity: str = "info"
    interrupt_id: str | None = None


class ToolPayloadV1(RuntimeEventPayload):
    schema_id = "tool.v1"

    tool_name: str
    status: str
    duration_ms: int = 0
    redacted_input_summary: str = ""
    step_id: str = ""


class ValidationPayloadV1(RuntimeEventPayload):
    schema_id = "validation.v1"

    valid: bool
    error_count: int = 0
    warning_count: int = 0
    stage: str = ""
    rule_ids_failed: tuple[str, ...] = ()


class InterruptPayloadV1(RuntimeEventPayload):
    schema_id = "interrupt.v1"

    interrupt_type: str
    blocking: bool
    recommended_action: str
    metadata: dict[str, ObservabilityAttributeValue] = Field(default_factory=dict)

    @field_validator("metadata", mode="before")
    @classmethod
    def _coerce_metadata(cls, value: object) -> dict[str, ObservabilityAttributeValue]:
        if not isinstance(value, dict):
            return {}
        return coerce_observability_attribute_mapping(value)


class HumanPayloadV1(RuntimeEventPayload):
    schema_id = "human.v1"

    request_id: str
    option_selected: str
    operator_id: str | None = None
    comment: str | None = None


class HandoffPayloadV1(RuntimeEventPayload):
    schema_id = "handoff.v1"

    from_agent: str
    to_agent: str
    capability: str = ""
    artifact_ids: tuple[str, ...] = ()


class DelegationGrantedPayloadV1(RuntimeEventPayload):
    schema_id = "delegation_granted.v1"

    parent_agent_id: str
    child_agent_id: str
    node_id: str
    rationale: str = ""
    requested_permission_scopes: tuple[str, ...] = ()
    effective_permission_scopes: tuple[str, ...] = ()
    permission_scopes: tuple[str, ...] = ()


AGENT_SELECTION_MAX_CANDIDATES = 16
AGENT_SELECTION_MAX_TEXT = 256


class AgentCandidateRecordV1(BaseModel):
    """One considered agent: match evidence and routing-policy admission, not Execution admission."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: str = Field(max_length=AGENT_SELECTION_MAX_TEXT)
    matched: bool
    score: float = 0.0
    rationale: str = Field(default="", max_length=AGENT_SELECTION_MAX_TEXT)
    routable: bool | None = None
    rejection_reason: str = Field(default="", max_length=AGENT_SELECTION_MAX_TEXT)


class AgentSelectionPayloadV1(RuntimeEventPayload):
    schema_id = "agent_selection.v1"

    requested_agent_id: str = ""
    selected_agent_id: str
    capability: str = ""
    match_score: float | None = None
    selection_reason: str = ""
    fallback_used: bool = False
    candidate_decisions: tuple[AgentCandidateRecordV1, ...] = Field(
        default=(), max_length=AGENT_SELECTION_MAX_CANDIDATES
    )
    candidate_count: int = 0


class GraphNodePayloadV1(RuntimeEventPayload):
    schema_id = "graph_node.v1"

    node_id: str
    status: str
    agent_id: str = ""
    message: str = ""


class LlmCallPayloadV1(RuntimeEventPayload):
    schema_id = "llm_call.v1"

    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str | None = None
    label: str = ""


class LlmCallPayloadV2(RuntimeEventPayload):
    schema_id = "llm_call.v2"

    model: str = ""
    provider: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str | None = None
    label: str = ""
    model_input_messages_hash: str = ""
    execution_scope: str = "primary_model_call"


class LlmCallPayloadV3(RuntimeEventPayload):
    schema_id = "llm_call.v3"

    model: str = ""
    provider: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str | None = None
    label: str = ""
    model_input_messages_hash: str = ""
    execution_scope: ModelCallExecutionScope = ModelCallExecutionScope.PRIMARY_MODEL_CALL
    context_assembly_event_id: str = ""

    @field_validator("execution_scope", mode="before")
    @classmethod
    def _validate_execution_scope(cls, value: object) -> ModelCallExecutionScope:
        if isinstance(value, ModelCallExecutionScope):
            return value
        if isinstance(value, str):
            try:
                return ModelCallExecutionScope(value)
            except ValueError as exc:
                raise ValueError("execution_scope must be a known ModelCallExecutionScope") from exc
        raise ValueError("execution_scope must be ModelCallExecutionScope")


class TraceBridgePayloadV1(RuntimeEventPayload):
    """Wrapper for trace-bridged diagnostic detail."""

    schema_id = "trace_bridge.v1"

    trace_event_id: str
    trace_step: str
    trace_component: str
    trace_seq: int
    message: str
    source: str = "trace_bridge"
    diagnostic_schema_id: str = ""
    diagnostic_data: dict[str, ObservabilityAttributeValue] = Field(default_factory=dict)

    @field_validator("diagnostic_data", mode="before")
    @classmethod
    def _coerce_diagnostic_data(cls, value: object) -> dict[str, ObservabilityAttributeValue]:
        if not isinstance(value, dict):
            return {}
        return coerce_observability_attribute_mapping(value)


class SkillResolvedPayloadV1(RuntimeEventPayload):
    schema_id = "skill_resolved.v1"

    skill_ids: tuple[str, ...]
    tool_ids: tuple[str, ...]
    prompt_instruction_ids: tuple[str, ...]
    policy_fragment_ids: tuple[str, ...]
    risk_tier: str


class ContextAssemblyPayloadV1(RuntimeEventPayload):
    schema_id = "context_assembly.v1"

    node_id: str
    summary_tier: str | None = None
    context_original_chars: int
    context_final_chars: int
    trimmed: bool = False
    engine_id: str = ""


class ContextCandidatePayloadV1(RuntimeEventPayload):
    schema_id = "context_candidate.v1"

    provider_id: str
    fragment_count: int = 0
    engine_id: str = ""
    drop_reason: str = ""
    provider_version: str = ""


class ContextAssemblyPayloadV2(RuntimeEventPayload):
    schema_id = "context_assembly.v2"

    node_id: str
    summary_tier: str | None = None
    context_original_chars: int
    context_final_chars: int
    trimmed: bool = False
    engine_id: str = ""
    step_index: int | None = None
    step_kind: str | None = None
    fragment_token_cost: int = 0
    estimated_cost_microusd: int = 0


class ContextAssemblyPayloadV3(RuntimeEventPayload):
    schema_id = "context_assembly.v3"

    node_id: str
    summary_tier: str | None = None
    context_original_chars: int
    context_final_chars: int
    trimmed: bool = False
    engine_id: str = ""
    step_index: int | None = None
    step_kind: str | None = None
    fragment_token_cost: int = 0
    estimated_cost_microusd: int = 0
    model_input_messages_hash: str = ""
    token_counter_strategy_id: str = ""
    compaction_strategy_id: str = ""
    degradation_policy_id: str = ""


class ContextAssemblyPayloadV4(RuntimeEventPayload):
    schema_id = "context_assembly.v4"

    node_id: str
    summary_tier: str | None = None
    context_original_chars: int
    context_final_chars: int
    trimmed: bool = False
    engine_id: str = ""
    step_index: int | None = None
    step_kind: str | None = None
    fragment_token_cost: int = 0
    estimated_cost_microusd: int = 0
    model_input_messages_hash: str = ""
    token_counter_strategy_id: str = ""
    compaction_strategy_id: str = ""
    degradation_policy_id: str = ""
    context_decision_evidence_fingerprint: str = ""


class TaskLifecyclePayloadV1(RuntimeEventPayload):
    schema_id = "task_lifecycle.v1"

    task_state: str
    message: str = ""
    capability: str = ""
    source: str = "task_lifecycle"


class ExecutionFailurePayloadV1(RuntimeEventPayload):
    schema_id = "execution_failure.v1"

    failure_kind: ExecutionFailureKind
    safe_summary: str = Field(max_length=256)
    failure_code: str | None = Field(default=None, max_length=128)


class ExternalOperationFailurePayloadV1(RuntimeEventPayload):
    schema_id = "external_operation_failure.v1"

    execution_id: ExecutionId
    operation_attempt_id: str = Field(min_length=1, max_length=128)
    provider_id: str = Field(min_length=1, max_length=128)
    operation_type: str = Field(min_length=1, max_length=128)
    failure_kind: ExternalOperationFailureKind
    retryable: bool = False
    evidence_refs: tuple[str, ...] = ()

    @field_validator("execution_id", mode="before")
    @classmethod
    def _validate_execution_id(cls, value: object) -> ExecutionId:
        return validate_execution_id(value)
