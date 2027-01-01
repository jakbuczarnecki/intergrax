# © Artur Czarnecki. All rights reserved.

"""CON-P-18 ``FamilyAssetEntry`` (SFP-S12-01): catalog metadata of a reusable family asset.

Metadata only (ADR-SFX-005): the asset lives where ``content_ref`` says and is bound by
``content_digest``. The entry grants nothing and installs nothing.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from ..contracts import (
    ArrayOf,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    PrincipalRef,
    SfxContractModel,
    Slug,
    Timestamp,
)
from ..contracts.base import SfxArtifactRecord, bounded, sorted_set

AssetKind = Literal["SEMANTIC_MAPPING", "RULE_PACK", "EVALUATION_SET", "INTEGRATION_PATTERN"]


class AssetProvenance(SfxContractModel):
    origin: Literal["CUSTOMER_DELIVERY", "FACTORY_SYNTHETIC"]
    #: The customer whose delivery produced the asset; none for an asset made on synthetic data.
    customer_ref: Identifier | None
    source_scenario_id: Identifier
    source_refs: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    produced_by: PrincipalRef
    produced_at: Timestamp

    @model_validator(mode="after")
    def _a_customer_delivery_names_its_customer(self) -> Self:
        if (self.customer_ref is None) != (self.origin == "FACTORY_SYNTHETIC"):
            raise ValueError("exactly a customer delivery names a customer")
        return self


class ReuseRight(SfxContractModel):
    """A recorded right to offer the asset to one other customer."""

    customer_ref: Identifier
    granted_by: PrincipalRef
    #: Where the right is written down (contract clause, signed consent).
    basis_ref: Identifier
    granted_at: Timestamp


class FamilyAssetEntry(SfxArtifactRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.family_asset_entry.v1"

    schema_version: Literal["sfx.family_asset_entry.v1"]
    family_id: Slug
    asset_id: Slug
    asset_kind: AssetKind
    title: Annotated[str, bounded(200)]
    summary: Annotated[str, bounded(2000)]
    content_digest: Digest
    content_ref: Annotated[str, bounded(512)]
    provenance: AssetProvenance
    #: The person who stated that the asset holds no customer data; the screen alone cannot prove it.
    attested_by: PrincipalRef
    #: Whether the asset was compared with the values of the customer data it came from.
    source_values_check: Literal["COMPARED", "NOT_MEASURED"]
    reuse_rights: Annotated[ArrayOf[ReuseRight], sorted_set("customer_ref")]

    @model_validator(mode="after")
    def _rights_are_for_others_and_given_by_people(self) -> Self:
        if self.attested_by.actor_kind != "HUMAN":
            raise ValueError("a person attests that the asset holds no customer data")
        if any(item.granted_by.actor_kind != "HUMAN" for item in self.reuse_rights):
            raise ValueError("a person grants a right to reuse")
        if self.reuse_rights and self.provenance.customer_ref is None:
            raise ValueError("a synthetic asset of the factory needs no right")
        if any(item.customer_ref == self.provenance.customer_ref for item in self.reuse_rights):
            raise ValueError("a right is for another customer")
        return self

    def offered_to(self, customer_ref: str) -> bool:
        owner = self.provenance.customer_ref
        return owner is None or owner == customer_ref or any(r.customer_ref == customer_ref for r in self.reuse_rights)
