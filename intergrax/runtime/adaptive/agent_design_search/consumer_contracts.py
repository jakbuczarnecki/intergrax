# © Artur Czarnecki. All rights reserved.

"""Versioned public contracts that AHE consumers read (AHE-W8-01).

Consumers supply evidence produced by their own admitted executions and receive advice or evidence
references. No contract here grants execution or promotion authority, runs a candidate or records an
acceptance. Consumer-side wiring stays with the consumer's owner.

Consumers outside the ADAS package import these through ``public_contract`` only.

Version policy (AHS-W8-01): ``adas.consumer.v1`` changes only additively, with defaulted fields. A
removed, renamed or re-typed field needs ``adas.consumer.v2`` with a reader that still accepts v1.
A record written without ``contract_version`` is v1; an unknown version is refused.
"""

from __future__ import annotations

from datetime import timedelta
from enum import StrEnum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from intergrax.contracts.evaluation_contracts import EvalDataset
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import SelectionDecision
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import ArmEvidence, SelectionPolicy
from intergrax.runtime.adaptive.agent_design_search.resource_economics import AdasResourceRecommendation
from intergrax.runtime.adaptive.contracts import ProfileArtifactType

ADAS_CONSUMER_CONTRACT_VERSION: Literal["adas.consumer.v1"] = "adas.consumer.v1"


class ConsumerContractError(ValueError):
    """A consumer request names evidence that is missing, foreign or inconsistent."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScenarioDesignRequest(_Frozen):
    """One scenario design question: already executed arms on one dataset and one pinned policy."""

    contract_version: Literal["adas.consumer.v1"] = ADAS_CONSUMER_CONTRACT_VERSION
    tenant_id: str = Field(min_length=1)
    scenario_ref: str = Field(min_length=1)
    dataset: EvalDataset
    policy: SelectionPolicy
    baseline: ArmEvidence
    candidates: tuple[ArmEvidence, ...] = Field(min_length=1)


class ScenarioDesignAdvice(_Frozen):
    contract_version: Literal["adas.consumer.v1"] = ADAS_CONSUMER_CONTRACT_VERSION
    authorizes_execution: Literal[False] = False
    authorizes_promotion: Literal[False] = False
    tenant_id: str
    scenario_ref: str
    policy_digest: str
    decision: SelectionDecision
    resource_recommendation: AdasResourceRecommendation | None = None


class AdasSearchRequest(_Frozen):
    """One search question. It grants no execution: the ADAS owner admits it, or refuses it.

    Scope envelope and baseline configuration come from admission, not from the consumer.
    ``None`` in an optional field keeps the ADAS default. Budgets have no default.
    """

    contract_version: Literal["adas.consumer.v1"] = ADAS_CONSUMER_CONTRACT_VERSION
    objective_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    application_id: str | None = None
    task_class: str = Field(min_length=1)
    target_capability: str = Field(min_length=1)
    goal_summary: str = Field(min_length=1)
    success_metric: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    dataset_content_digest: str = Field(min_length=1)
    acceptance_criteria_ref: str = Field(min_length=1)
    baseline_version_id: str = Field(min_length=1)
    admitted_configuration_surface: tuple[str, ...] | None = None
    min_utility_delta: float | None = None
    max_candidates: int | None = None
    aggregate_token_allowance: float
    aggregate_monetary_allowance: float
    deadline_at: AwareDatetime
    created_by: str = Field(min_length=1)
    created_at: AwareDatetime

    @field_validator("dataset_content_digest")
    @classmethod
    def _bare_dataset_digest(cls, value: str) -> str:
        """Accept ``sha256:<hex>`` (as ``EvalDataset`` reports it) or bare hex; keep bare hex."""
        digest = value.removeprefix("sha256:")
        if len(digest) != 64 or not set(digest) <= set("0123456789abcdef"):
            raise ValueError("dataset digest must be a lowercase SHA-256, with or without the sha256: prefix")
        return digest


class AdasSelectionOutcome(StrEnum):
    SELECT_CANDIDATE = "select_candidate"
    RETAIN_BASELINE = "retain_baseline"
    ABSTAIN = "abstain"


class AdasCandidateOutcome(_Frozen):
    """One candidate of a search; ``None`` means the search did not record the value."""

    candidate_id: str
    configuration_digest: str | None = None
    selection_outcome: AdasSelectionOutcome | None = None
    utility_delta: float | None = None
    composite: bool = False


class AdasSearchResult(_Frozen):
    """What one search recorded. Selected is not promoted; unknown consumption is ``None``."""

    contract_version: Literal["adas.consumer.v1"] = ADAS_CONSUMER_CONTRACT_VERSION
    authorizes_promotion: Literal[False] = False
    tenant_id: str
    workspace_id: str
    search_run_id: str
    objective_id: str
    status: str
    selection_outcome: AdasSelectionOutcome | None = None
    selected_candidate_id: str | None = None
    stop_reason: str | None = None
    candidates: tuple[AdasCandidateOutcome, ...] = ()
    execution_ids: tuple[str, ...] = ()
    tokens_consumed: float | None = None
    monetary_consumed: float | None = None


class AdasExperienceRequest(_Frozen):
    """One scoped experience retrieval at an explicit time. ``None`` keeps the ADAS default."""

    contract_version: Literal["adas.consumer.v1"] = ADAS_CONSUMER_CONTRACT_VERSION
    tenant_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    task_class: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    reference_time: AwareDatetime
    max_age: timedelta | None = None
    min_confidence: float | None = None


class AdasExperienceItem(_Frozen):
    experience_id: str
    candidate_id: str
    outcome: Literal["verified_improvement", "counterexample"]
    surface: str
    prior_value: str | int | None
    replacement_value: str | int | None
    change_scope: Literal["invariant", "domain"]
    evidence_bundle_id: str
    evidence_bundle_digest: str
    confidence: float
    observed_at: AwareDatetime
    task_class: str | None = None
    domain: str | None = None


class AdasExperienceResult(_Frozen):
    """Advisory experience. ``truncated`` means counterexamples may be missing."""

    contract_version: Literal["adas.consumer.v1"] = ADAS_CONSUMER_CONTRACT_VERSION
    authorizes_execution: Literal[False] = False
    tenant_id: str
    workspace_id: str
    items: tuple[AdasExperienceItem, ...]
    rejected_reasons: tuple[str, ...] = ()
    truncated: bool


class AdasPromotionStage(StrEnum):
    SHADOW = "shadow"
    CANARY = "canary"
    PRODUCTION = "production"


class AdasPromotionProposal(_Frozen):
    """A proposal for one promotion stage. Approval and attestations stay with their owners."""

    contract_version: Literal["adas.consumer.v1"] = ADAS_CONSUMER_CONTRACT_VERSION
    authorizes_promotion: Literal[False] = False
    proposal_id: str = Field(min_length=1)
    stage: AdasPromotionStage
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
    canary_traffic_percent: float = 0.0
    canary_tenant_allowlist: tuple[str, ...] = ()
    change_ticket_ref: str = ""


class ConsumerEvidenceClass(StrEnum):
    SYNTHETIC = "synthetic"
    MEASURED = "measured"


class W7EvidenceReference(_Frozen):
    """Pointer to one AHE-W7 qualification dossier; the evidence class is the producer's claim."""

    tenant_id: str = Field(min_length=1)
    protocol_digest: str = Field(min_length=1)
    evidence_digest: str = Field(min_length=1)
    evidence_class: ConsumerEvidenceClass
    protocol_approved: bool

    @property
    def measured(self) -> bool:
        return self.evidence_class is ConsumerEvidenceClass.MEASURED and self.protocol_approved


class IntelligencePackage(StrEnum):
    """Intelligence packages AHE contributes to (AHE architecture 5.13)."""

    II_W7_01 = "II-W7-01"
    II_W7_02 = "II-W7-02"
    II_W7_03 = "II-W7-03"
    II_W7_04 = "II-W7-04"
    II_W7_05 = "II-W7-05"
    II_W7_06 = "II-W7-06"


class EvidenceSupply(StrEnum):
    """Whether references were supplied. Never a statement that a package is satisfied."""

    SUPPLIED = "supplied"
    PARTIAL = "partial"
    MISSING = "missing"


class IntelligencePackageEvidence(_Frozen):
    package: IntelligencePackage
    supply: EvidenceSupply
    references: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()
    w7_evidence: tuple[str, ...] = ()


class IntelligenceEvidenceMap(_Frozen):
    contract_version: Literal["adas.consumer.v1"] = ADAS_CONSUMER_CONTRACT_VERSION
    closes_intelligence_packages: Literal[False] = False
    tenant_id: str
    workspace_id: str
    packages: tuple[IntelligencePackageEvidence, ...]
    limitations: tuple[str, ...]


CONSUMER_CONTRACTS: tuple[type[BaseModel], ...] = (
    ScenarioDesignRequest,
    ScenarioDesignAdvice,
    W7EvidenceReference,
    IntelligencePackageEvidence,
    IntelligenceEvidenceMap,
)

# The four public contracts of AHS-W8-01 (experience retrieval is a request and a result).
ADAS_PUBLIC_CONTRACTS: tuple[type[BaseModel], ...] = (
    AdasSearchRequest,
    AdasSearchResult,
    AdasExperienceRequest,
    AdasExperienceResult,
    AdasPromotionProposal,
)
