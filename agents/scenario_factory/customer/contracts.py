# © Artur Czarnecki. All rights reserved.

"""Records of opening and closing a customer (SFP-S13-08). None of them holds customer content."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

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
from ..contracts.base import (
    ArrayOf,
    NonEmptyArrayOf,
    NonNegativeInt,
    PositiveInt,
    SfxContractModel,
    bounded,
    sorted_set,
)

Text = Annotated[str, bounded(500)]
MemberRole = Literal["admin", "member", "observer"]
ClosureStage = Literal["STOPPED", "EXPORTED"]
StoreTreatment = Literal["ERASED_VERIFIED", "KEPT", "NOT_PERSISTED", "NOT_PROVEN"]


class CustomerMember(SfxContractModel):
    principal_id: Identifier
    role: MemberRole
    #: May record approving decisions; an observer never does.
    approves: bool

    @model_validator(mode="after")
    def _observers_only_read(self) -> Self:
        if self.approves and self.role == "observer":
            raise ValueError("an observer reads only; it cannot approve")
        return self


class CustomerLimits(SfxContractModel):
    #: Longest retention a processing record of this customer may state, counted from its creation.
    retention_days: PositiveInt
    max_processings: PositiveInt


class CustomerOrder(SfxContractModel):
    """What a person states to open a customer."""

    #: The workspaces of the customer; the first one also holds the customer's own records.
    workspace_ids: NonEmptyArrayOf[Identifier]
    members: Annotated[NonEmptyArrayOf[CustomerMember], sorted_set("principal_id")]
    limits: CustomerLimits

    @model_validator(mode="after")
    def _can_work(self) -> Self:
        if len(set(self.workspace_ids)) != len(self.workspace_ids):
            raise ValueError("a workspace is named twice")
        if sum(member.approves for member in self.members) < 2:
            raise ValueError("name two approving members: nobody approves what they wrote")
        if not any(member.role == "admin" for member in self.members):
            raise ValueError("name at least one admin member")
        return self


class CustomerProfile(SfxArtifactRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.customer_profile.v1"

    schema_version: Literal["sfx.customer_profile.v1"]
    order: CustomerOrder


class CustomerClosureRequest(SfxArtifactRecord):
    """The wish to close; a second person approves exactly this digest before anything happens."""

    SCHEMA_ID: ClassVar[str] = "sfx.customer_closure_request.v1"

    schema_version: Literal["sfx.customer_closure_request.v1"]
    #: A code, not free text: this record outlives the customer data.
    reason_code: Identifier
    profile_digest: Digest
    workspace_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    member_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]


class CustomerClosureApprovalRef(SfxRecord):
    """A person's approval of exactly one closure request, backed by a decision binding."""

    SCHEMA_ID: ClassVar[str] = "sfx.customer_closure_approval_ref.v1"

    schema_version: Literal["sfx.customer_closure_approval_ref.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    work_item_id: Identifier
    binding_id: Identifier
    approval_kind: Literal["CUSTOMER_CLOSURE"]
    work_artifact_version_ref: WorkArtifactVersionLocator
    approved_artifact_digest: Digest
    decision_proposal_ref: DecisionProposalLocator
    approver: HumanApprover
    created_at: Timestamp


class RemovedRecord(SfxContractModel):
    workspace_id: Identifier
    artifact_id: Identifier
    version: PositiveInt
    schema_id: Identifier
    digest: Digest


class RemovedObject(SfxContractModel):
    """Source bytes, named by the digest only."""

    workspace_id: Identifier
    digest: Digest
    #: The processing that held it, or ``referenced-by-records``.
    held_by: Text


class RemovedDirectory(SfxContractModel):
    """A directory the factory made for one job or one deployed version, named without its root."""

    store: Literal["job_workspace", "scenario_runtime"]
    workspace_id: Identifier
    name: Text


class KeptField(SfxContractModel):
    """A field of a kept record that a person may want to decide on."""

    workspace_id: Identifier
    artifact_id: Identifier
    version: PositiveInt
    field: Text
    contains: Literal["free_text", "member_identifier"]


class StoppedDeployment(SfxContractModel):
    workspace_id: Identifier
    scenario_id: Identifier
    deployment_id: Identifier
    incident_id: Identifier


class CustomerClosureProgress(SfxArtifactRecord):
    """Where a closing stands; a repeated call goes on from the latest version."""

    SCHEMA_ID: ClassVar[str] = "sfx.customer_closure_progress.v1"

    schema_version: Literal["sfx.customer_closure_progress.v1"]
    request_digest: Digest
    stage: ClosureStage
    #: Records created before this instant are the ones the export covers.
    export_period_end: Timestamp
    stopped: ArrayOf[StoppedDeployment]
    #: Set at ``EXPORTED``: the plan of the deletion, made while everything was still readable.
    export_manifest_digest: Digest | None = None
    records: ArrayOf[RemovedRecord] = ()
    objects: ArrayOf[RemovedObject] = ()
    directories: ArrayOf[RemovedDirectory] = ()
    #: Written after the export; erased without being in it.
    unexported: ArrayOf[RemovedRecord] = ()


class StoreEntry(SfxContractModel):
    store_id: Identifier
    treatment: StoreTreatment
    reason: Text


class KeptClass(SfxContractModel):
    name: Identifier
    reason: Text
    count: NonNegativeInt


class NotProvenItem(SfxContractModel):
    name: Identifier
    reason: Text


class CustomerClosureProof(SfxArtifactRecord):
    """What closing removed, what it kept and why, and what it cannot prove."""

    SCHEMA_ID: ClassVar[str] = "sfx.customer_closure_proof.v1"

    schema_version: Literal["sfx.customer_closure_proof.v1"]
    request_digest: Digest
    approver: HumanApprover
    export_manifest_digest: Digest
    #: Source bytes are deleted and not part of the export.
    source_content_exported: Literal[False]
    stopped: ArrayOf[StoppedDeployment]
    removed_records: ArrayOf[RemovedRecord]
    removed_objects: ArrayOf[RemovedObject]
    #: Written after the export and erased without being in it.
    removed_without_export: ArrayOf[RemovedRecord]
    deletion_proofs: ArrayOf[Digest]
    removed_directories: ArrayOf[RemovedDirectory]
    #: Work items of the customer, each left with a neutral title and no description.
    neutral_work_items: NonNegativeInt
    memberships_revoked: NonNegativeInt
    authority_grants_revoked: NonNegativeInt
    stores: Annotated[NonEmptyArrayOf[StoreEntry], sorted_set("store_id")]
    kept: Annotated[NonEmptyArrayOf[KeptClass], sorted_set("name")]
    #: Free text and member identifiers that stay readable in the kept records, field by field.
    kept_fields: ArrayOf[KeptField]
    not_proven: Annotated[NonEmptyArrayOf[NotProvenItem], sorted_set("name")]
