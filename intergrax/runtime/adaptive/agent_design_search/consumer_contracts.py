# © Artur Czarnecki. All rights reserved.

"""Versioned public contracts that AHE consumers read (AHE-W8-01).

Consumers supply evidence produced by their own admitted executions and receive advice or evidence
references. No contract here grants execution or promotion authority, runs a candidate or records an
acceptance. Consumer-side wiring stays with the consumer's owner.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from intergrax.contracts.evaluation_contracts import EvalDataset
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import SelectionDecision
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import ArmEvidence, SelectionPolicy
from intergrax.runtime.adaptive.agent_design_search.resource_economics import AdasResourceRecommendation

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
