# © Artur Czarnecki. All rights reserved.

"""Records of the customer data plane (SFP-S7-02, CON-P-01). None of them holds customer content."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import StringConstraints, model_validator

from agents.scenario_factory.contracts.base import (
    ArrayOf,
    ArtifactVersionRef,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    SfxArtifactRecord,
    SfxContractModel,
    Timestamp,
    sorted_set,
)

from .environment import CustomerEnvironmentClass, DataOrigin, DecisionReference, missing_decisions

PROCESSING_SCHEMA_ID = "sfx.customer_data_processing_record.v1"
HOLDING_SCHEMA_ID = "sfx.customer_data_holding.v1"
DELETION_PROOF_SCHEMA_ID = "sfx.customer_data_deletion_proof.v1"

ShortText = Annotated[str, StringConstraints(min_length=1, max_length=500)]
MaskedUse = Literal["MODEL_CALL", "LOG", "REPORT"]
DeletionTrigger = Literal["REQUEST", "EXPIRY"]
StoreStatus = Literal["ERASED_VERIFIED", "NOT_ERASED", "NO_CUSTOMER_CONTENT", "NOT_PERSISTED", "NOT_PROVEN"]


class SubProcessor(SfxContractModel):
    name: ShortText
    purpose: ShortText
    location: ShortText


class FieldPermission(SfxContractModel):
    """A field the processing record allows to be used unmasked, and where."""

    table: ShortText
    column: ShortText
    uses: Annotated[NonEmptyArrayOf[MaskedUse], sorted_set()]


class CustomerDataProcessingRecord(SfxArtifactRecord):
    """Why, what, how long and by whom; without a valid one no customer class takes data in."""

    SCHEMA_ID = PROCESSING_SCHEMA_ID

    schema_version: Literal["sfx.customer_data_processing_record.v1"]
    processing_id: Identifier
    mission_id: Identifier
    data_origin: DataOrigin
    legal_basis: ShortText
    purpose: ShortText
    environment_classes: Annotated[NonEmptyArrayOf[CustomerEnvironmentClass], sorted_set()]
    #: The data in scope: the declared origins of the sources that may be taken in.
    source_origins: Annotated[NonEmptyArrayOf[ShortText], sorted_set()]
    retention_until: Timestamp
    #: Stated even when there is none.
    sub_processors: ArrayOf[SubProcessor]
    decisions: Annotated[ArrayOf[DecisionReference], sorted_set("decision_id")] = ()
    unmasked_fields: ArrayOf[FieldPermission] = ()

    @model_validator(mode="after")
    def _customer_data_is_decided(self) -> CustomerDataProcessingRecord:
        if self.data_origin == "CUSTOMER":
            missing = missing_decisions(self.decisions, ("OD-P-01", "OD-P-02", "OD-P-03"))
            if missing:
                raise ValueError(f"customer data needs the signed decision references of {', '.join(missing)}")
        return self


class DataHoldingRecord(SfxArtifactRecord):
    """Which content was released under a processing record; written before the release."""

    SCHEMA_ID = HOLDING_SCHEMA_ID

    schema_version: Literal["sfx.customer_data_holding.v1"]
    processing_id: Identifier
    state: Literal["OPEN", "DELETION_REQUESTED"]
    content_digests: Annotated[ArrayOf[Digest], sorted_set()]


class StoreProof(SfxContractModel):
    store_id: Identifier
    owner: ShortText
    status: StoreStatus
    detail: ShortText


class DataDeletionProof(SfxArtifactRecord):
    """What was erased and what is not proven, by digest and store name, without content."""

    SCHEMA_ID = DELETION_PROOF_SCHEMA_ID

    schema_version: Literal["sfx.customer_data_deletion_proof.v1"]
    processing_id: Identifier
    processing_ref: ArtifactVersionRef
    trigger: DeletionTrigger
    #: ``OWNED_STORES_ERASED`` says nothing about the stores listed as not proven.
    outcome: Literal["OWNED_STORES_ERASED", "NOT_ERASED"]
    content_digests: Annotated[ArrayOf[Digest], sorted_set()]
    stores: Annotated[NonEmptyArrayOf[StoreProof], sorted_set("store_id")]
    missing_platform: NonEmptyArrayOf[ShortText]
