# © Artur Czarnecki. All rights reserved.

"""The proposal package and the human decision to hand it out (SFP-S8-08).

Every statement holds the text of one stored record, its proof level and the record it is from.
``proof_level`` is ``None`` where no run shows the statement; that is said, never raised.
There is no member for a price, a service level or a return (HP-3, OD-P-07).
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Final, Literal, Self

from pydantic import model_validator

from ..contracts import (
    ArtifactVersionRef,
    DecisionProposalLocator,
    Digest,
    HumanApprover,
    Identifier,
    SfxArtifactRecord,
    SfxRecord,
    Timestamp,
    WorkArtifactVersionLocator,
)
from ..contracts.base import ArrayOf, NonEmptyArrayOf, SfxContractModel, bounded
from ..intake.environment import EnvironmentClass

PartName = Literal["FINDINGS", "ASSESSMENT", "ALTERNATIVES", "EVALUATION_PLAN"]
PART_NAMES: Final[tuple[PartName, ...]] = ("FINDINGS", "ASSESSMENT", "ALTERNATIVES", "EVALUATION_PLAN")
COMMITMENT_NOTICE: Final = (
    "This package is no offer: it commits no price, service level or return. Commercial terms are not part of it."
)
Text = Annotated[str, bounded(2000)]


class Detail(SfxContractModel):
    """One labelled value of the source record, beside its text."""

    name: Identifier
    value: Text


class ProposalStatement(SfxContractModel):
    part: PartName
    text: Text
    proof_level: Literal["TECHNICAL"] | None
    evidence_refs: ArrayOf[Annotated[str, bounded(200)]]
    source_ref: ArtifactVersionRef
    #: JSON pointer of the member of the source record the text is taken from.
    source_member: Annotated[str, bounded(200)]
    details: ArrayOf[Detail]

    @model_validator(mode="after")
    def _level_has_its_evidence(self) -> Self:
        if (self.proof_level is None) == bool(self.evidence_refs):
            raise ValueError("a statement names evidence exactly when it states a proof level")
        return self


class ProposalPart(SfxContractModel):
    part: PartName
    present: bool
    note: Text


class ProposalPackage(SfxArtifactRecord):
    """One version of the basis for the customer's decision; all four parts are named."""

    SCHEMA_ID: ClassVar[str] = "sfx.proposal_package.v1"

    schema_version: Literal["sfx.proposal_package.v1"]
    run_id: Identifier | None
    environment_class: EnvironmentClass | None
    parts: NonEmptyArrayOf[ProposalPart]
    statements: ArrayOf[ProposalStatement]
    commitment_notice: Text

    @model_validator(mode="after")
    def _every_part_is_named(self) -> Self:
        if tuple(item.part for item in self.parts) != PART_NAMES:
            raise ValueError(f"name each part once, in the order {', '.join(PART_NAMES)}")
        present = {item.part for item in self.parts if item.present}
        if {item.part for item in self.statements} != present:
            raise ValueError("a part is present exactly when it has a statement")
        return self


class ProposalApprovalRef(SfxRecord):
    """A person's approval of exactly one package digest, backed by a decision binding."""

    SCHEMA_ID: ClassVar[str] = "sfx.proposal_approval_ref.v1"

    schema_version: Literal["sfx.proposal_approval_ref.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    work_item_id: Identifier
    binding_id: Identifier
    approval_kind: Literal["PROPOSAL_EXPORT"]
    work_artifact_version_ref: WorkArtifactVersionLocator
    approved_artifact_digest: Digest
    decision_proposal_ref: DecisionProposalLocator
    approver: HumanApprover
    created_at: Timestamp
