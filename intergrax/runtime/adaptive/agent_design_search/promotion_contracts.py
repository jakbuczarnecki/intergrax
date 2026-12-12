# © Artur Czarnecki. All rights reserved.

"""ADAS governed promotion contracts (AHE-W6-01..05) and the consumed owner ports.

ADAS builds the request from sealed evidence and records what it did. Approval belongs to
Governance, evaluation attestations to Evaluation and Execution, and the pointer compare-and-set
to the AHI profile mutation store. The default ports grant nothing.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from intergrax.contracts.canonical_payload_hash import canonical_json_bytes
from intergrax.runtime.adaptive.contracts import ProfileArtifactType


class PromotionError(ValueError):
    """Base error of the ADAS promotion boundary."""


class PromotionEvidenceError(PromotionError):
    """Mandatory evidence is missing, failed or bound to something else."""

    def __init__(self, gaps: Sequence[str]) -> None:
        self.gaps = tuple(gaps)
        super().__init__("promotion evidence incomplete: " + ", ".join(self.gaps))


class PromotionApprovalError(PromotionError):
    """No authority approved exactly this request."""


class PromotionConflictError(PromotionError):
    """Configuration state or operation identity no longer matches the request."""


class PromotionStage(StrEnum):
    SHADOW = "shadow"
    CANARY = "canary"
    PRODUCTION = "production"


class RollbackTrigger(StrEnum):
    UTILITY_BELOW_THRESHOLD = "utility_below_threshold"
    REGRESSION_ABOVE_THRESHOLD = "regression_above_threshold"
    COST_ABOVE_BUDGET = "cost_above_budget"
    ADVERSARIAL_FAILURE = "adversarial_failure"
    OPERATOR_REJECTION = "operator_rejection"
    POLICY_VIOLATION = "policy_violation"
    PRODUCTION_INCIDENT = "production_incident"


class PromotionEvidenceKind(StrEnum):
    SECURITY_ADVERSARIAL = "security_adversarial"
    SHADOW_EVALUATION = "shadow_evaluation"
    CANARY_EVALUATION = "canary_evaluation"


class PromotionOperationState(StrEnum):
    PENDING = "pending"
    COMMITTED = "committed"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AgentCandidatePromotionRequest(_Frozen):
    """Exact candidate, version and scope binding of one promotion stage."""

    stage: PromotionStage
    tenant_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    task_class: str = Field(min_length=1)
    artifact_type: ProfileArtifactType
    objective_id: str
    candidate_id: str
    evidence_bundle_id: str
    evidence_bundle_digest: str
    candidate_configuration_digest: str
    baseline_version_id: str
    target_version_id: str
    requested_by: str = Field(min_length=1)
    canary_traffic_percent: float = Field(default=0.0, ge=0.0, le=50.0)

    @property
    def operation_id(self) -> str:
        digest = hashlib.sha256(canonical_json_bytes(self.model_dump(mode="json"))).hexdigest()
        return f"adas_promotion_{digest}"


class PromotionApproval(_Frozen):
    """A Governance decision bound to one request identity."""

    approval_id: str = Field(min_length=1)
    operation_id: str
    tenant_id: str
    workspace_id: str
    approver_id: str = Field(min_length=1)
    expires_at: AwareDatetime


class PromotionEvidenceAttestation(_Frozen):
    """An owner's verdict about one candidate. ``None`` effects means unknown, never zero."""

    kind: PromotionEvidenceKind
    tenant_id: str
    workspace_id: str
    candidate_id: str
    evidence_bundle_digest: str
    stage_operation_id: str | None = None
    passed: bool
    external_effects_observed: int | None = Field(default=None, ge=0)
    evidence_ref: str = Field(min_length=1)
    issued_by: str = Field(min_length=1)


class PromotionOperation(_Frozen):
    """ADAS record of one promotion or rollback operation and the authority it ran under."""

    operation_id: str
    request: AgentCandidatePromotionRequest
    state: PromotionOperationState
    approval_id: str
    approver_id: str
    recorded_at: datetime
    rollback_of: str | None = None
    rollback_trigger: RollbackTrigger | None = None
    rollback_evidence_ref: str | None = None


class PromotionAuthorityPort(Protocol):
    """Governance-owned approval. Re-read on every mutation, so revocation takes effect."""

    def approval_for(self, request: AgentCandidatePromotionRequest) -> PromotionApproval | None: ...


class PromotionEvidencePort(Protocol):
    """Evaluation and Execution owned attestations for a promotion request."""

    def attestations_for(self, request: AgentCandidatePromotionRequest) -> Sequence[PromotionEvidenceAttestation]: ...


class DenyingPromotionAuthority:
    def approval_for(self, request: AgentCandidatePromotionRequest) -> PromotionApproval | None:
        return None


class NoPromotionEvidence:
    def attestations_for(self, request: AgentCandidatePromotionRequest) -> Sequence[PromotionEvidenceAttestation]:
        return ()
