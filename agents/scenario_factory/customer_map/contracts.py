# © Artur Czarnecki. All rights reserved.

"""Records of the customer map, the repeated diagnosis and the proposed next scenario (SFP-S16-06).

The map and the proposal are computed on each read and never stored as a truth of their own.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from ..contracts.base import (
    ArrayOf,
    ArtifactVersionRef,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    NonNegativeInt,
    PositiveInt,
    SfxArtifactRecord,
    SfxContractModel,
    SfxRecord,
    Timestamp,
    bounded,
    sorted_set,
)
from ..portfolio.contracts import Amount, PortfolioFinding, State
from ..register.contracts import RegisteredScenario, RegisterGap

Text = Annotated[str, bounded(1000)]

LinkState = Literal[
    "OK",
    "OUTPUT_GONE",
    "MEANING_DIFFERS",
    "SOURCE_MISSING",
    "SOURCE_WITHDRAWN",
    "USER_WITHDRAWN",
    "LINK_WITHDRAWN",
    "SOURCE_SUSPENDED",
    "SUSPENSION_UNKNOWN",
    "UNREADABLE",
]
ResultKind = Literal["SANDBOX_RUN", "EVALUATION_VERDICT", "VALUE_ESTIMATE", "VALUE_MEASURED", "HANDED_OVER"]
DeltaStatus = Literal["GONE", "STILL_THERE", "CHANGED", "NEW", "NOT_COMPARABLE"]
CandidateBasis = Literal["FOUND_BY", "SAME_NAME_AS_SOURCE"]


class MapLink(SfxContractModel):
    """One use of one scenario's output by another, as declared, with its state now."""

    user_scenario_id: Identifier
    source_scenario_id: Identifier
    output_id: Identifier
    kind: Literal["RESULT", "EVENT"]
    #: What passes over the link, as the user of it confirmed it.
    meaning: Text
    input_id: Identifier | None
    state: LinkState
    reason: Text
    user_declaration_version: PositiveInt
    #: ``None`` when the source offers from its specification, without a declaration of its own.
    source_declaration_version: PositiveInt | None
    source_package_versions: ArrayOf[Annotated[str, bounded(64)]]


class MapResult(SfxContractModel):
    scenario_id: Identifier
    kind: ResultKind
    artifact_ref: ArtifactVersionRef
    #: The verdict the record states; ``None`` for a value record.
    outcome: Identifier | None


class UncoveredNeed(SfxContractModel):
    """A loss the diagnosis found that no scenario was opened for."""

    opportunity_id: Identifier
    state: State
    found_by: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    findings: NonEmptyArrayOf[PortfolioFinding]
    #: The amounts of the losses of those findings, per currency.
    amounts: Annotated[ArrayOf[Amount], sorted_set("currency")]


class MapTerm(SfxContractModel):
    term_id: Identifier
    scenario_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    open_conflict: bool


class CustomerMap(SfxRecord):
    """A read model over the register, the links, the customer model, the results and the portfolio."""

    SCHEMA_ID: ClassVar[str] = "sfx.customer_map.v1"

    schema_version: Literal["sfx.customer_map.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    complete: bool
    scenarios: ArrayOf[RegisteredScenario]
    links: ArrayOf[MapLink]
    results: ArrayOf[MapResult]
    uncovered_needs: ArrayOf[UncoveredNeed]
    terms: ArrayOf[MapTerm]
    gaps: ArrayOf[RegisterGap]


class RediagnosisRequest(SfxArtifactRecord):
    """One repeated diagnosis asked for after one measured effect; the envelope names the diagnosis."""

    SCHEMA_ID: ClassVar[str] = "sfx.rediagnosis_request.v1"

    schema_version: Literal["sfx.rediagnosis_request.v1"]
    effect_ref: ArtifactVersionRef
    effect_scenario_id: Identifier
    deployment_id: Identifier
    start_key: Annotated[str, bounded(500)]
    earlier_run_id: Identifier
    #: Attempts of one effect are versions of this record; only a refused one is followed by another.
    attempt: PositiveInt
    refused_run_id: Identifier | None
    refused_reason: Text | None

    @model_validator(mode="after")
    def _refusal_is_whole(self) -> Self:
        if (self.refused_run_id is None) != (self.refused_reason is None):
            raise ValueError("a refused attempt names its run and its reason")
        return self


class RulePack(SfxContractModel):
    """The rules a run used: the built package and the blueprint it ran."""

    package_tree_digest: Digest
    blueprint_digest: Digest


class ComparedRun(SfxContractModel):
    run_id: Identifier
    run_digest: Digest
    observed_at: Timestamp
    rules: RulePack
    hypotheses_not_compared: NonNegativeInt


class DeltaItem(SfxContractModel):
    status: DeltaStatus
    reason: Text
    earlier_findings: ArrayOf[PortfolioFinding]
    later_findings: ArrayOf[PortfolioFinding]
    earlier_amounts: ArrayOf[Amount]
    later_amounts: ArrayOf[Amount]


class DiagnosisDelta(SfxArtifactRecord):
    """What a repeated diagnosis says against the earlier one. Finding nothing new is a complete result."""

    SCHEMA_ID: ClassVar[str] = "sfx.diagnosis_delta.v1"

    schema_version: Literal["sfx.diagnosis_delta.v1"]
    effect_ref: ArtifactVersionRef
    request_ref: ArtifactVersionRef
    earlier: ComparedRun
    later: ComparedRun
    same_rules: bool
    items: ArrayOf[DeltaItem]
    #: No loss is new or changed.
    nothing_new: bool
    statement: Annotated[str, bounded(500)]


class CandidateLink(SfxContractModel):
    """A link the next scenario could have. It is a candidate: nobody has confirmed it."""

    basis: CandidateBasis
    source_scenario_id: Identifier
    output_id: Identifier
    kind: Literal["RESULT", "EVENT"]
    meaning: Text
    confirmed: Literal[False] = False


class NextStepCandidate(SfxContractModel):
    rank: PositiveInt
    opportunity_id: Identifier
    state: State
    findings: NonEmptyArrayOf[PortfolioFinding]
    proof_level: Literal["TECHNICAL"]
    evidence_refs: Annotated[NonEmptyArrayOf[Annotated[str, bounded(200)]], sorted_set()]
    #: As the runs state them; see ``statement`` of the proposal.
    amounts: ArrayOf[Amount]
    runs_seen: PositiveInt
    first_seen: Timestamp
    candidate_links: ArrayOf[CandidateLink]
    unknowns: NonEmptyArrayOf[Text]


class NextStepProposal(SfxRecord):
    """Possible next scenarios from the portfolio, in a stated order. A person chooses."""

    SCHEMA_ID: ClassVar[str] = "sfx.next_step_proposal.v1"

    schema_version: Literal["sfx.next_step_proposal.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    ordering_rule: Annotated[str, bounded(500)]
    statement: Annotated[str, bounded(500)]
    candidates: ArrayOf[NextStepCandidate]
