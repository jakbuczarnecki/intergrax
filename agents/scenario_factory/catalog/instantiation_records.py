# © Artur Czarnecki. All rights reserved.

"""Records of a scenario started from a family, and of how much it reused (SFP-S12-03).

The ratio is metric G-1 of ``SFX_METRICS.md``. The family assets are listed by what happened to each of
them; they are not a second ratio. Neither record carries an approval of the source scenario.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Final, Literal

from ..contracts import (
    ArrayOf,
    ArtifactVersionRef,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    ScenarioApprovalRef,
    SfxContractModel,
    Slug,
)
from ..contracts.base import NonNegativeInt, PositiveInt, SfxArtifactRecord, bounded, sorted_set
from ..contracts.design import Resolution
from .family_records import AssetKind

#: How the ratio is counted; stored with every value.
REUSE_METHOD: Final = (
    "G-1 of SFX_METRICS.md: the capability bindings of the approved blueprint of this scenario whose resolution "
    "is REUSE_AS_IS or REUSE_WITH_CONFIGURATION, divided by all its capability bindings, times 10000, rounded down"
)

#: UNCHANGED and CHANGED compare content digests with the asset the scenario started from.
AssetStatus = Literal["UNCHANGED", "CHANGED", "NEW", "NOT_USED"]
#: UNCHANGED = REUSE_AS_IS, CONFIGURED = REUSE_WITH_CONFIGURATION, CHANGED = EXTEND, NEW = NEW_REQUIRED.
BindingStatus = Literal["UNCHANGED", "CONFIGURED", "CHANGED", "NEW"]


class StartingAsset(SfxContractModel):
    asset_kind: AssetKind
    asset_id: Slug
    content_digest: Digest
    entry_ref: ArtifactVersionRef


class FamilyInstantiation(SfxArtifactRecord):
    """What a second scenario of a family started from."""

    SCHEMA_ID: ClassVar[str] = "sfx.family_instantiation.v1"

    schema_version: Literal["sfx.family_instantiation.v1"]
    family_id: Slug
    customer_ref: Identifier
    source_scenario_id: Identifier
    lineage_ref: ArtifactVersionRef
    assets: Annotated[NonEmptyArrayOf[StartingAsset], sorted_set("asset_kind", "asset_id")]


class AssetOutcome(SfxContractModel):
    asset_kind: AssetKind
    asset_id: Slug
    status: AssetStatus
    #: The content the scenario uses, as declared by the person who measures; none for NOT_USED.
    used_digest: Digest | None
    reason: Annotated[str, bounded(1000)] | None


class BindingOutcome(SfxContractModel):
    binding_id: Identifier
    capability_id: Identifier
    resolution: Resolution
    status: BindingStatus


class FamilyReuseRecord(SfxArtifactRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.family_reuse_record.v1"

    schema_version: Literal["sfx.family_reuse_record.v1"]
    instantiation_ref: ArtifactVersionRef
    blueprint_ref: ArtifactVersionRef
    #: The approval of this scenario's own blueprint.
    approval: ScenarioApprovalRef
    method: Annotated[str, bounded(500)]
    bindings: Annotated[NonEmptyArrayOf[BindingOutcome], sorted_set("binding_id")]
    reused_bindings: NonNegativeInt
    total_bindings: PositiveInt
    ratio_basis_points: NonNegativeInt
    assets: Annotated[ArrayOf[AssetOutcome], sorted_set("asset_kind", "asset_id")]
    #: Everything not taken over as it was: ``binding:<capability>`` and ``asset:<kind>/<id>``.
    had_to_change: Annotated[ArrayOf[Annotated[str, bounded(500)]], sorted_set()]
