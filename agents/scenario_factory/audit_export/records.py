# © Artur Czarnecki. All rights reserved.

"""The manifest of one audit export and the human decision to hand it out."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from ..contracts import (
    DecisionProposalLocator,
    Digest,
    HumanApprover,
    Identifier,
    SfxArtifactRecord,
    SfxRecord,
    Timestamp,
    WorkArtifactVersionLocator,
)
from ..contracts.base import ArrayOf, NonEmptyArrayOf, NonNegativeInt, SfxContractModel, bounded, sorted_set
from ..metering.contracts import MeteredPeriod


class AuditFileDigest(SfxContractModel):
    path: Annotated[str, bounded(256)]
    sha256: Digest


class CustomerAuditManifest(SfxArtifactRecord):
    """Every file of one export with its digest; the human decision is bound to this record."""

    SCHEMA_ID: ClassVar[str] = "sfx.customer_audit_manifest.v1"

    schema_version: Literal["sfx.customer_audit_manifest.v1"]
    period: MeteredPeriod
    workspace_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    files: Annotated[ArrayOf[AuditFileDigest], sorted_set("path")]
    record_count: NonNegativeInt
    decision_count: NonNegativeInt
    write_count: NonNegativeInt
    unknown_outcome_count: NonNegativeInt
    finding_count: NonNegativeInt
    absence_count: NonNegativeInt
    masked_count: NonNegativeInt


class AuditExportApprovalRef(SfxRecord):
    """A person's approval of exactly one manifest digest, backed by a decision binding."""

    SCHEMA_ID: ClassVar[str] = "sfx.audit_export_approval_ref.v1"

    schema_version: Literal["sfx.audit_export_approval_ref.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    work_item_id: Identifier
    binding_id: Identifier
    approval_kind: Literal["AUDIT_EXPORT"]
    work_artifact_version_ref: WorkArtifactVersionLocator
    approved_artifact_digest: Digest
    decision_proposal_ref: DecisionProposalLocator
    approver: HumanApprover
    created_at: Timestamp
