# © Artur Czarnecki. All rights reserved.

"""Records of the portfolio (SFP-S8-09): what a run sighted, what a person decided, and the view over both.

A loss is the same loss when it shares an identity key of SFP-S8-02 (record, content or item). Only
the digests of the keys are kept, so a business identity is not copied out of the finding.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from agents.scenario_factory.contracts.base import (
    ArrayOf,
    ArtifactVersionRef,
    CurrencyCode,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    NonNegativeInt,
    PrincipalRef,
    SfxArtifactRecord,
    SfxContractModel,
    SfxRecord,
    Timestamp,
    bounded,
    sorted_set,
)

Choice = Literal["ACCEPTED", "DECLINED"]
State = Literal["NEW", "ASSESSED", "ACCEPTED", "DECLINED"]
HistoryKind = Literal["FOUND", "AMOUNT_CHANGED", "DECIDED"]
Total = Annotated[str, bounded(100)]


class Amount(SfxContractModel):
    currency: CurrencyCode
    amount: Total


class SightedLine(SfxContractModel):
    finding_id: Identifier
    finding_digest: Digest
    line_id: Identifier
    currency: CurrencyCode
    amount: Total
    #: False when another line of the same run already counted this loss.
    counted: bool
    loss_keys: Annotated[NonEmptyArrayOf[Digest], sorted_set()]


class OpportunitySighting(SfxArtifactRecord):
    """The losses of one diagnostic run, recomputed by the factory when the run is taken in."""

    SCHEMA_ID: ClassVar[str] = "sfx.opportunity_sighting.v1"

    schema_version: Literal["sfx.opportunity_sighting.v1"]
    run_id: Identifier
    run_digest: Digest
    observed_at: Timestamp
    lines: Annotated[ArrayOf[SightedLine], sorted_set("finding_id", "line_id")]
    #: Hypotheses of the run: they state no loss and are no opportunity.
    hypotheses: NonNegativeInt


class OpportunityDecision(SfxArtifactRecord):
    """What a person decided about one opportunity; it stays with the loss keys, not with a run."""

    SCHEMA_ID: ClassVar[str] = "sfx.opportunity_decision.v1"

    schema_version: Literal["sfx.opportunity_decision.v1"]
    opportunity_id: Identifier
    choice: Choice
    loss_keys: Annotated[NonEmptyArrayOf[Digest], sorted_set()]
    #: The amounts the person saw.
    amounts: Annotated[ArrayOf[Amount], sorted_set("currency")]
    decided_by: PrincipalRef
    reason: Annotated[str, bounded(1000)]


class PortfolioFinding(SfxContractModel):
    scenario_id: Identifier
    run_id: Identifier
    finding_id: Identifier
    finding_digest: Digest
    line_id: Identifier


class AssessedAs(SfxContractModel):
    assessment_ref: ArtifactVersionRef
    option_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]


class HistoryEvent(SfxContractModel):
    at: Timestamp
    kind: HistoryKind
    amounts: ArrayOf[Amount]
    choice: Choice | None
    by: PrincipalRef | None


class AnsweredBy(SfxContractModel):
    """A scenario opened to answer an opportunity."""

    scenario_id: Identifier
    work_item_id: Identifier
    build_entry_ref: ArtifactVersionRef


class OpportunityBuildEntry(SfxArtifactRecord):
    """The new scenario opened from an accepted opportunity. The envelope names that scenario.

    It carries no approval: everything copied into the scenario is a proposal a person still confirms.
    """

    SCHEMA_ID: ClassVar[str] = "sfx.opportunity_build_entry.v1"

    schema_version: Literal["sfx.opportunity_build_entry.v1"]
    opportunity_id: Identifier
    decision_ref: ArtifactVersionRef
    loss_keys: Annotated[NonEmptyArrayOf[Digest], sorted_set()]
    #: The amounts of the accepted decision.
    amounts: Annotated[ArrayOf[Amount], sorted_set("currency")]
    findings: NonEmptyArrayOf[PortfolioFinding]
    problem_statement_ref: ArtifactVersionRef


class PortfolioEntry(SfxContractModel):
    opportunity_id: Identifier
    state: State
    findings: NonEmptyArrayOf[PortfolioFinding]
    #: As the latest run that saw the loss states them; nothing is converted.
    amounts: ArrayOf[Amount]
    first_seen: Timestamp
    last_seen: Timestamp
    assessments: ArrayOf[AssessedAs]
    decision_ref: ArtifactVersionRef | None
    changed_since_decision: bool
    loss_keys: Annotated[NonEmptyArrayOf[Digest], sorted_set()]
    history: NonEmptyArrayOf[HistoryEvent]
    answered_by: ArrayOf[AnsweredBy] = ()


class OpportunityPortfolio(SfxRecord):
    """SFX-CON-P-24. Derived from stored records only; the same records give the same content."""

    SCHEMA_ID: ClassVar[str] = "sfx.opportunity_portfolio.v1"

    schema_version: Literal["sfx.opportunity_portfolio.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    entries: ArrayOf[PortfolioEntry]
    hypotheses_not_listed: NonNegativeInt
    statement: Annotated[str, bounded(500)]
