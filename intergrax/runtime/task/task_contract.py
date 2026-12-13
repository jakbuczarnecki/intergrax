# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Strongly typed task intake, runtime state and result contracts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from intergrax.runtime.long_running.runtime_checkpoint import RuntimeCheckpoint

from pydantic import BaseModel, ConfigDict, Field, field_validator

from intergrax.contracts.agent_decision import HumanRequest
from intergrax.contracts.agent_governance_hitl import (
    AgentGovernanceGrantLifecycleRecord,
    AgentGovernanceHumanApprovalPending,
)
from intergrax.contracts.autonomy_level import AutonomyLevel
from intergrax.contracts.context_assembly import TaskContextAssemblyOptions
from intergrax.contracts.declarative_hitl import (
    DeclarativeHitlApprovalGrant,
    DeclarativeHitlPendingApproval,
)
from intergrax.contracts.execution_identity import (
    AttemptId,
    ExecutionId,
    validate_attempt_id,
    validate_execution_id,
)
from intergrax.contracts.execution_interrupt import ExecutionInterrupt
from intergrax.contracts.governed_continuation_grant import GovernedContinuationApprovalGrant
from intergrax.contracts.human_approver import HumanApproverEvidence
from intergrax.contracts.physical_delegation_governance import (
    PhysicalDelegationContinuationApprovalGrant,
    PhysicalDelegationGovernedContinuation,
)
from intergrax.runtime.human.models import HumanResponseVerdict

TASK_CONTRACT_METADATA_KEY = "task_contract.v1"
VERDICT_APPROVE = "approve"
VERDICT_REJECT = "reject"
VERDICT_ESCALATE = "escalate"


class TaskIsolationOptions(BaseModel):
    shadow_workspace: bool = False
    shadow_workspace_cleanup: bool = False
    sandbox: bool = False
    sandbox_cleanup: bool = False


class TaskHumanInput(BaseModel):
    response_text: str | None = None
    verdict: str | None = None
    pause_id: str | None = None
    human_request_id: str | None = None
    approver: HumanApproverEvidence | None = None

    @property
    def is_resumed(self) -> bool:
        return self.verdict == VERDICT_APPROVE

    @property
    def is_rejected(self) -> bool:
        return self.verdict == VERDICT_REJECT

    @property
    def is_escalated(self) -> bool:
        return self.verdict == VERDICT_ESCALATE


class TaskGovernanceOptions(BaseModel):
    require_human_approval: bool = False
    require_human_on_critical: bool = True
    high_risk: bool = False
    autonomy_level: AutonomyLevel | None = None
    max_interrupts_per_run: int = Field(default=16, ge=1, le=256)


class TaskLongRunningOptions(BaseModel):
    """Intake options for durable / resumable tasks (§26, F.4)."""

    enabled: bool = False
    notify_channel: str | None = None
    checkpoint_on_pause: bool = True
    resume_token: str | None = None


class TaskExecutionOptions(BaseModel):
    """User-provided intake options for a task."""

    isolation: TaskIsolationOptions = Field(default_factory=TaskIsolationOptions)
    human: TaskHumanInput = Field(default_factory=TaskHumanInput)
    governance: TaskGovernanceOptions = Field(default_factory=TaskGovernanceOptions)
    long_running: TaskLongRunningOptions = Field(default_factory=TaskLongRunningOptions)
    context: TaskContextAssemblyOptions = Field(default_factory=TaskContextAssemblyOptions)


class EscalationStep(BaseModel):
    level: int
    target: str
    message: str = ""


class TaskPauseRecord(BaseModel):
    pause_id: str
    task_id: str
    human_request_id: str
    reason: str = ""
    created_at: str = ""
    schema_version: str = "pause_record.v1"


class HumanApprovalResolution(BaseModel):
    """Canonical human decision bound to one exact pause/request lifecycle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    pause_id: str
    human_request_id: str
    verdict: HumanResponseVerdict
    approver: HumanApproverEvidence
    resolved_at: str
    run_id: str | None = None
    attempt_id: AttemptId | None = None
    execution_id: ExecutionId | None = None
    response_text: str | None = None
    schema_version: str = "human_approval_resolution.v2"

    @field_validator("attempt_id", mode="before")
    @classmethod
    def _validate_attempt_id(cls, value: object | None) -> AttemptId | None:
        if value is None:
            return None
        return validate_attempt_id(value)

    @field_validator("execution_id", mode="before")
    @classmethod
    def _validate_execution_id(cls, value: object | None) -> ExecutionId | None:
        if value is None:
            return None
        return validate_execution_id(value)


class TaskGovernanceState(BaseModel):
    paused: bool = False
    projected_continuation_id: str | None = None
    projected_continuation_revision: int | None = Field(default=None, ge=1)
    projected_continuation_lifecycle_state: str | None = None
    projected_continuation_payload_digest: str | None = None
    human_request: HumanRequest | None = None
    human_request_created_at: str | None = None
    human_request_expires_at: str | None = None
    execution_interrupt: ExecutionInterrupt | None = None
    pause_record: TaskPauseRecord | None = None
    hitl_resolution: HumanApprovalResolution | None = None
    escalation_level: int = 0
    escalation_target: str | None = None
    escalation_chain: list[EscalationStep] = Field(default_factory=list)
    declarative_hitl_pending: DeclarativeHitlPendingApproval | None = None
    declarative_hitl_grant: DeclarativeHitlApprovalGrant | None = None
    agent_governance_hitl_pending: AgentGovernanceHumanApprovalPending | None = None
    agent_governance_human_approval_grant: AgentGovernanceGrantLifecycleRecord | None = None
    governed_continuation_grant: GovernedContinuationApprovalGrant | None = None
    physical_delegation_governed_continuation: PhysicalDelegationGovernedContinuation | None = None
    physical_delegation_continuation_grant: PhysicalDelegationContinuationApprovalGrant | None = None


class TaskClassificationState(BaseModel):
    value: str | None = None
    requested_capability: str | None = None
    unsupported_reason: str | None = None
    risk_level: str | None = None
    confidence: float | None = None
    rationale: str | None = None
    classifier_source: str | None = None


class TaskOrchestrationState(BaseModel):
    plan_id: str | None = None
    graph_id: str | None = None
    needs_more_information: bool = False
    checkpoint_id: str | None = None
    checkpoint_revision: int | None = None
    resume_token: str | None = None
    progress_message: str = ""
    runtime_checkpoint: RuntimeCheckpoint | None = None


class TaskRuntimeState(BaseModel):
    classification: TaskClassificationState = Field(default_factory=TaskClassificationState)
    orchestration: TaskOrchestrationState = Field(default_factory=TaskOrchestrationState)
    governance: TaskGovernanceState = Field(default_factory=TaskGovernanceState)


class TaskValidationSummary(BaseModel):
    valid: bool = False
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class TaskExecutionMetrics(BaseModel):
    cost: float = 0.0
    total_tokens: int = 0
    runtime_events: int = 0
    task_trace_events: int = 0
    unmeasured_executions: int = 0


class TaskIsolationSummary(BaseModel):
    shadow_workspace_id: str | None = None
    shadow_artifact_count: int | None = None
    sandbox_session_id: str | None = None
    sandbox_operation_count: int | None = None


class TaskRetryRecord(BaseModel):
    attempt: int
    agent_id: str
    alternate_agent_id: str | None = None
    reason: str = ""


class TaskOrchestrationSummary(BaseModel):
    classification: str = ""
    plan_id: str = ""
    graph_id: str = ""
    graph_node_count: int = 0
    agent_count: int = 0
    agent_ids: list[str] = Field(default_factory=list)
    retry_count: int = 0
    retries: list[TaskRetryRecord] = Field(default_factory=list)
    all_completed: bool = False


class TaskResultSummary(BaseModel):
    validation: TaskValidationSummary = Field(default_factory=TaskValidationSummary)
    metrics: TaskExecutionMetrics = Field(default_factory=TaskExecutionMetrics)
    isolation: TaskIsolationSummary = Field(default_factory=TaskIsolationSummary)
    orchestration: TaskOrchestrationSummary = Field(default_factory=TaskOrchestrationSummary)
    escalation_level: int = 0
    escalation_chain: list[EscalationStep] = Field(default_factory=list)
    governance_human_request: dict[str, Any] | None = None
    checkpoint_id: str | None = None
    resume_token: str | None = None
    progress_message: str = ""


class TaskContractPayload(BaseModel):
    """Serialized typed contract embedded in metadata for cross-layer transport."""

    options: TaskExecutionOptions = Field(default_factory=TaskExecutionOptions)
    runtime: TaskRuntimeState = Field(default_factory=TaskRuntimeState)
