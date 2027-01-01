# © Artur Czarnecki. All rights reserved.

"""CON-P-09 ``SystemInventory``: the customer's systems, their data and operations, providers and gaps (SFP-S9-01).

The record is bound to one scenario specification and one catalog view. Every operation of every
system is covered exactly once, by a matched catalog provider or by a gap that states its class
(the UCA ``DiscoveryCompletionOutcome`` vocabulary) and a way to close it.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from ..contracts import (
    ArrayOf,
    DataClassification,
    Identifier,
    InventoryRef,
    NonNegativeInt,
    SfxArtifactRecord,
    SfxContractModel,
)
from ..contracts.base import ArtifactVersionRef, NonEmptyArrayOf, bounded, sorted_set

OperationAccess = Literal["READ", "WRITE"]
# How a system can be reached; the platform has no way of its own to consume the two "ONLY" channels (SFP-S9-04).
AccessChannel = Literal["DIRECT", "MCP_SERVER_ONLY", "AUTOMATION_PLATFORM_ONLY"]
GapClass = Literal["missing_capability", "conflict", "incomplete", "unavailable"]
ClosingRoute = Literal[
    "DECLARE_PROVIDER_CLAIM",
    "EXTEND_PROVIDER",
    "ACQUIRE_CAPABILITY",
    "SELECT_SOURCE",
    "RESTORE_CATALOG_SOURCES",
    "REPAIR_CATALOG_IDENTITY",
    "REQUEST_PLATFORM_SUPPORT",
]


class DataSet(SfxContractModel):
    data_id: Identifier
    description: Annotated[str, bounded(500)]
    classification: DataClassification


class SystemOperation(SfxContractModel):
    operation_id: Identifier
    access: OperationAccess
    data_id: Identifier


class MatchedProvider(SfxContractModel):
    """One catalog capability that serves some operations of a system, with why it does."""

    capability_id: Identifier
    operation_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    evidence_ref: Identifier


class SystemGap(SfxContractModel):
    operation_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    gap_class: GapClass
    closing_route: ClosingRoute
    detail: Annotated[str, bounded(1000)]


class InventorySystem(SfxContractModel):
    system_id: Identifier
    name: Annotated[str, bounded(200)]
    product: Annotated[str, bounded(200)]
    reached_through: AccessChannel = "DIRECT"
    integration_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    data: Annotated[NonEmptyArrayOf[DataSet], sorted_set("data_id")]
    operations: Annotated[NonEmptyArrayOf[SystemOperation], sorted_set("operation_id")]
    providers: Annotated[ArrayOf[MatchedProvider], sorted_set("capability_id")]
    gaps: Annotated[ArrayOf[SystemGap], sorted_set("operation_ids")]

    @model_validator(mode="after")
    def _covered_once(self) -> Self:
        data_ids = {item.data_id for item in self.data}
        if any(operation.data_id not in data_ids for operation in self.operations):
            raise ValueError("an operation names data that the system does not list")
        covered = [op for part in (*self.providers, *self.gaps) for op in part.operation_ids]
        if sorted(covered) != [operation.operation_id for operation in self.operations]:
            raise ValueError("every operation has exactly one matched provider or one gap")
        return self

    def operation(self, operation_id: str) -> SystemOperation | None:
        return next((item for item in self.operations if item.operation_id == operation_id), None)

    def provider_of(self, operation_id: str) -> MatchedProvider | None:
        return next((item for item in self.providers if operation_id in item.operation_ids), None)


class SystemInventory(SfxArtifactRecord):
    """CON-P-09. What the customer has and what is missing, for one scenario."""

    SCHEMA_ID: ClassVar[str] = "sfx.system_inventory.v1"

    schema_version: Literal["sfx.system_inventory.v1"]
    specification_ref: ArtifactVersionRef
    inventory_ref: InventoryRef
    systems: Annotated[NonEmptyArrayOf[InventorySystem], sorted_set("system_id")]
    gap_count: NonNegativeInt

    @model_validator(mode="after")
    def _count_matches(self) -> Self:
        if self.gap_count != sum(len(system.gaps) for system in self.systems):
            raise ValueError("gap_count must equal the number of gaps")
        return self

    def system(self, system_id: str) -> InventorySystem | None:
        return next((item for item in self.systems if item.system_id == system_id), None)
