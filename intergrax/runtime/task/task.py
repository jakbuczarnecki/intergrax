# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator

from intergrax.contracts.accepted_goal import GoalRevisionRef
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.decision_authoritative_exposure import AuthoritativeDecisionExposure
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    RunId,
    TaskId,
    mint_task_id,
    validate_task_id,
)
from intergrax.contracts.partial_result_contract import PartialResultContract
from intergrax.contracts.task_envelope import TaskEnvelope

if TYPE_CHECKING:
    from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest

from intergrax.runtime.task.task_contract import (
    TaskExecutionOptions,
    TaskResultSummary,
    TaskRuntimeState,
)
from intergrax.runtime.task.task_state import (
    TaskState,
    task_state_requires_authoritative_exposure,
)

# Reserved envelope metadata key carrying ``Task.accepted_goal_ref``. Execution admission
# verifies the reference against the accepted goal source; the envelope grants nothing.
ENVELOPE_GOAL_REF_KEY = "accepted_goal_ref.v1"


def _goal_ref_from_envelope(raw: object) -> GoalRevisionRef | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"goal_id", "revision", "digest"}:
        raise ValueError("envelope accepted goal reference is malformed")
    return GoalRevisionRef(**raw)


class TaskContext(BaseModel):
    """Lightweight task context for capability routing."""

    capability: str | None = None
    intent: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Task(BaseModel):
    """Normalized task object (canonical architecture §23, §41)."""

    task_id: TaskId = Field(default_factory=mint_task_id)

    @field_validator("task_id", mode="before")
    @classmethod
    def _validate_task_id_field(cls, value: object) -> TaskId:
        return validate_task_id(value)

    tenant_id: str
    user_id: str

    @field_validator("tenant_id")
    @classmethod
    def _non_empty_tenant_id(cls, value: str) -> str:
        if not value or not str(value).strip():
            raise ValueError("tenant_id must be non-empty")
        return str(value).strip()

    session_id: str | None = None
    agent_id: str | None = None
    message: str = ""
    state: TaskState = TaskState.CREATED
    context: TaskContext = Field(default_factory=TaskContext)
    options: TaskExecutionOptions = Field(default_factory=TaskExecutionOptions)
    runtime: TaskRuntimeState = Field(default_factory=TaskRuntimeState)
    metadata: dict[str, Any] = Field(default_factory=dict)
    canonical_identity: RequestIdentity | None = None
    execution_authority: ParentExecutionAuthority | None = None
    # Accepted goal revision this work is for; verified at Execution admission (IIS-W2-02).
    accepted_goal_ref: GoalRevisionRef | None = None

    _registry: Any | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _hydrate_from_legacy_metadata(self) -> Task:
        from intergrax.runtime.task.task_metadata_bridge import (
            hydrate_task_from_metadata,
            metadata_needs_hydration,
        )

        if self.metadata.get("_hydrate_legacy") is False:
            return self
        if self.metadata.get("_hydrate_legacy") is True or metadata_needs_hydration(self):
            hydrate_task_from_metadata(self)
        return self

    @property
    def classification(self) -> str | None:
        return self.runtime.classification.value

    def sync_metadata(self) -> None:
        from intergrax.runtime.task.task_metadata_bridge import sync_task_metadata

        sync_task_metadata(self)

    def to_envelope(self) -> TaskEnvelope:
        from intergrax.contracts.task_envelope import TaskRiskTier, TaskSlaClass

        sla_raw = self.metadata.get("sla_class", TaskSlaClass.INTERACTIVE.value)
        risk_raw = self.metadata.get("risk_tier", TaskRiskTier.LOW.value)
        constraints = self.metadata.get("constraints", {})
        meta = {
            k: v
            for k, v in self.metadata.items()
            if k not in {"workspace_id", "sla_class", "risk_tier", "constraints", ENVELOPE_GOAL_REF_KEY}
        }
        if self.accepted_goal_ref is not None:
            meta[ENVELOPE_GOAL_REF_KEY] = asdict(self.accepted_goal_ref)
        return TaskEnvelope(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            message=self.message,
            session_id=self.session_id,
            agent_id=self.agent_id,
            workspace_id=self.metadata.get("workspace_id"),
            sla_class=TaskSlaClass(sla_raw),
            risk_tier=TaskRiskTier(risk_raw),
            constraints=dict(constraints) if isinstance(constraints, dict) else {},
            metadata=meta,
            canonical_identity=self.canonical_identity,
        )

    @classmethod
    def from_envelope(cls, envelope: TaskEnvelope) -> Task:
        metadata = dict(envelope.metadata)
        goal_ref = _goal_ref_from_envelope(metadata.pop(ENVELOPE_GOAL_REF_KEY, None))
        metadata["sla_class"] = envelope.sla_class.value
        metadata["risk_tier"] = envelope.risk_tier.value
        if envelope.constraints:
            metadata["constraints"] = dict(envelope.constraints)
        if envelope.workspace_id:
            metadata["workspace_id"] = envelope.workspace_id
        return cls(
            tenant_id=envelope.tenant_id,
            user_id=envelope.user_id,
            message=envelope.message,
            session_id=envelope.session_id,
            agent_id=envelope.agent_id,
            metadata=metadata,
            canonical_identity=envelope.canonical_identity,
            accepted_goal_ref=goal_ref,
        )

    def with_trusted_execution_authority(self, authority: ParentExecutionAuthority) -> Task:
        """Assign host/runtime-minted authority after the public intake boundary."""
        return self.model_copy(update={"execution_authority": authority})

    def to_runtime_request(self, *, run_id: RunId) -> RuntimeRequest:
        from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
        from intergrax.runtime.task.task_metadata_bridge import task_to_request_metadata

        if not self.agent_id:
            raise ValueError("Task.agent_id must be set before execution.")

        metadata = task_to_request_metadata(self)
        metadata["task_id"] = self.task_id
        metadata["run_id"] = run_id
        from intergrax.runtime.human.pause import HumanPauseCoordinator
        from intergrax.runtime.task.task_contract import (
            VERDICT_ESCALATE,
            VERDICT_REJECT,
        )

        human_verdict = self.options.human.verdict
        governance = self.runtime.governance
        if human_verdict not in (
            VERDICT_REJECT,
            VERDICT_ESCALATE,
        ) and HumanPauseCoordinator.is_approval_granted(self):
            metadata["human_approved"] = True
        elif human_verdict == VERDICT_REJECT or HumanPauseCoordinator.is_rejected(self):
            metadata["human_rejected"] = True

        return RuntimeRequest(
            agent_id=self.agent_id,
            user_id=self.user_id,
            session_id=self.session_id or f"sess_{uuid4().hex}",
            message=self.message,
            task_id=self.task_id,
            run_id=run_id,
            tenant_id=self.tenant_id,
            workspace_id=self.metadata.get("workspace_id"),
            metadata=metadata,
            canonical_identity=self.canonical_identity,
            execution_authority=self.execution_authority,
            hitl_resolution=governance.hitl_resolution,
            hitl_pause_record=governance.pause_record,
            runtime_checkpoint=self.runtime.orchestration.runtime_checkpoint,
        )


class TaskResult(BaseModel):
    task_id: str
    run_id: str | None = None
    state: TaskState
    answer: str = ""
    agent_id: str | None = None
    execution_result: AgentExecutionResult | None = None
    summary: TaskResultSummary = Field(default_factory=TaskResultSummary)
    partial: PartialResultContract | None = None
    authoritative_decision_exposure: AuthoritativeDecisionExposure[AgentExecutionResult] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _inject_summary_from_legacy(cls, data: Any) -> Any:
        if isinstance(data, dict) and "summary" not in data:
            metadata = data.get("metadata")
            if isinstance(metadata, dict) and (
                metadata.get("task_result.v1") is not None or metadata.get("validation_valid") is not None
            ):
                from intergrax.runtime.task.task_metadata_bridge import (
                    result_summary_from_metadata,
                )

                data = dict(data)
                data["summary"] = result_summary_from_metadata(metadata).model_dump()
        return data

    @model_validator(mode="after")
    def _validate_authoritative_decision_exposure_terminality(self) -> TaskResult:
        if task_state_requires_authoritative_exposure(self.state) and self.authoritative_decision_exposure is None:
            raise ValueError(
                "terminal TaskResult requires authoritative_decision_exposure",
            )
        return self

    def sync_metadata(self) -> None:
        from intergrax.runtime.task.task_metadata_bridge import sync_result_metadata

        sync_result_metadata(self)


# Importing the checkpoint module resolves the RuntimeCheckpoint forward reference that
# TaskOrchestrationState (and therefore Task) needs before it can be constructed.
from intergrax.runtime.long_running import runtime_checkpoint as _runtime_checkpoint  # noqa: E402, F401
