# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Canonical execution-attempt retry contracts (NPSC-5E/R1)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from intergrax.contracts.autonomous_work.obstacle_recovery import RecoveryStrategy
from intergrax.contracts.execution_terminal import ExecutionTerminalOutcome
from intergrax.contracts.resilience_policy import FailureClass


class ExecutionFailureKind(StrEnum):
    """Typed execution-attempt failure projection for retry eligibility."""

    RETRYABLE_TRANSIENT = "retryable_transient"
    RETRYABLE_TIMEOUT = "retryable_timeout"
    NON_RETRYABLE_PERMANENT = "non_retryable_permanent"
    GOVERNANCE_DENIED = "governance_denied"
    AUTHORITY_DENIED = "authority_denied"
    TRUST_DENIED = "trust_denied"
    CANCELLED = "cancelled"
    BUDGET_EXHAUSTED = "budget_exhausted"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    TERMINAL_SUCCESS = "terminal_success"
    TERMINAL_DENY = "terminal_deny"
    CONTRACT_ERROR = "contract_error"
    UNKNOWN_UNSAFE = "unknown_unsafe"
    UNKNOWN = "unknown"


class ObstacleClass(StrEnum):
    """II-OPR-06 failure classes (06.01..06.17); a routing key, not a failure taxonomy of its own."""

    UNAVAILABLE_MODEL = "unavailable_model"
    INVALID_PLAN = "invalid_plan"
    STALE_PLAN_REVISION = "stale_plan_revision"
    FAILED_AGENT = "failed_agent"
    LOST_WORKER = "lost_worker"
    PROCESS_INTERRUPTION = "process_interruption"
    DUPLICATE_DELIVERY = "duplicate_delivery"
    MALFORMED_TOOL_RESULT = "malformed_tool_result"
    CONTRADICTORY_EVIDENCE = "contradictory_evidence"
    UNCERTAIN_EXTERNAL_EFFECT = "uncertain_external_effect"
    UNAVAILABLE_PERMITTED_CAPABILITY = "unavailable_permitted_capability"
    EXHAUSTED_BUDGET = "exhausted_budget"
    STALLED_WORKFLOW = "stalled_workflow"
    PROVIDER_THROTTLING = "provider_throttling"
    WORKLOAD_OVERLOAD = "workload_overload"
    POISONED_EXPERIENCE = "poisoned_experience"
    TENANT_ISOLATION_ATTEMPT = "tenant_isolation_attempt"


class ObstacleUncertainty(StrEnum):
    TRANSIENT = "transient"
    TERMINAL = "terminal"
    UNCERTAIN = "uncertain"


class ObstacleRecoverability(StrEnum):
    """What the owner may do; the mapping itself never retries."""

    OWNER_BOUNDED_RECOVERY = "owner_bounded_recovery"
    RECONCILE_BEFORE_ANY_ACTION = "reconcile_before_any_action"
    NOT_RECOVERABLE = "not_recoverable"


class ObstacleOwner(StrEnum):
    MODEL_ADAPTERS = "model_adapters"
    PLANNING = "planning"
    AGENT_RUNTIME = "agent_runtime"
    EXECUTION = "execution"
    EXECUTION_RELIABILITY = "execution_reliability"
    TOOLS = "tools"
    DECISION_VERIFICATION = "decision_verification"
    EXECUTION_BUDGET = "execution_budget"
    CAPACITY_ADMISSION = "capacity_admission"
    ADAPTIVE_LEARNING = "adaptive_learning"
    TENANT_AUTHORITY = "tenant_authority"


@dataclass(frozen=True, slots=True)
class ObstacleSignalRef:
    """Declaring module, type and (for enum members) member of a signal an owner already raises."""

    module: str
    type_name: str
    member: str | None = None


@dataclass(frozen=True, slots=True)
class ObstacleDisposition:
    """How one obstacle is routed. ``obstacle_class=None`` is the unclassified safe stop."""

    obstacle_class: ObstacleClass | None
    signals: tuple[ObstacleSignalRef, ...]
    owner: ObstacleOwner
    recoverability: ObstacleRecoverability
    uncertainty: ObstacleUncertainty
    evidence: str
    safe_stop: ExecutionFailureKind
    forbidden: str

    def __post_init__(self) -> None:
        if self.safe_stop in (ExecutionFailureKind.RETRYABLE_TRANSIENT, ExecutionFailureKind.RETRYABLE_TIMEOUT):
            raise ValueError("obstacle safe stop must not be a retryable kind")


class ExecutionRetryAction(StrEnum):
    """Canonical recovery decision for execution-attempt retry."""

    FAIL = "fail"
    RETRY = "retry"
    CANCEL = "cancel"


class ExecutionFailureClassification(BaseModel):
    """Immutable typed failure classification for execution retry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: ExecutionFailureKind
    reason: str = Field(default="", max_length=512)
    failure_class: FailureClass | None = None
    has_unknown_side_effect: bool = False


class ExecutionRetryEligibilityRequest(BaseModel):
    """Inputs required to decide whether a new execution attempt may start."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    classification: ExecutionFailureClassification
    attempt_number: int = Field(ge=1, le=64)
    max_attempts: int = Field(ge=1, le=64)
    cancelled: bool = False
    terminal_outcome: ExecutionTerminalOutcome | None = None
    global_deadline_monotonic: float | None = None
    now_monotonic: float | None = None
    deadline_at_utc: datetime | None = None
    now_utc: datetime | None = None
    proposed_backoff_seconds: float = Field(default=0.0, ge=0.0)
    side_effect_idempotency_guaranteed: bool = False


class ExecutionRetryEligibilityResult(BaseModel):
    """Typed retry eligibility outcome."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: ExecutionRetryAction
    reason: str = Field(default="", max_length=512)
    backoff_delay_seconds: float = Field(default=0.0, ge=0.0)


class BackoffKind(StrEnum):
    """Replaceable backoff policy semantics."""

    FIXED = "fixed"
    EXPONENTIAL = "exponential"
    JITTERED = "jittered"
    NONE = "none"


class BackoffPolicyConfig(BaseModel):
    """Bounded backoff configuration for execution-attempt retry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: BackoffKind = BackoffKind.EXPONENTIAL
    base_delay_seconds: float = Field(default=0.25, ge=0.0)
    multiplier: float = Field(default=2.0, ge=1.0)
    max_delay_seconds: float = Field(default=30.0, gt=0.0)
    jitter_ratio: float = Field(default=0.2, ge=0.0, le=1.0)


@dataclass(frozen=True, slots=True)
class ExecutionRecoverySelection:
    """Why one recovery strategy was chosen (IIS-W6-02). A record, never an authorization."""

    obstacle: ObstacleDisposition | None
    classification: ExecutionFailureClassification
    chosen: RecoveryStrategy
    refused: tuple[tuple[RecoveryStrategy, str], ...]
    evidence: tuple[str, ...]
