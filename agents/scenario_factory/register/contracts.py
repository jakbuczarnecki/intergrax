# © Artur Czarnecki. All rights reserved.

"""``CustomerScenarioRegister`` (CON-P-21) and the few records it needs that no other owner keeps."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from ..contracts import LifecycleState, PrincipalRef, SfxRecord
from ..contracts.base import (
    ArrayOf,
    ArtifactVersionRef,
    Identifier,
    NonEmptyArrayOf,
    PositiveInt,
    SfxArtifactRecord,
    SfxContractModel,
    bounded,
    sorted_set,
)
from ..deployment.contracts import DeploymentEnvironment
from ..intake.environment import DataOrigin

ListingState = Literal["listed", "deprecated", "retired"]
ConnectionState = Literal["ACTIVE", "DISABLED", "REVOKED", "CHANGED", "UNKNOWN"]
GapSource = Literal[
    "LIFECYCLE", "CATALOG", "BLUEPRINT", "SPECIFICATION", "DEPLOYMENT", "OWNER", "INTEGRATION", "CONNECTION", "STORE"
]


class ScenarioOwnerDeclaration(SfxArtifactRecord):
    """The person at the customer who owns one scenario, as a person of the factory stated it."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_owner_declaration.v1"

    schema_version: Literal["sfx.scenario_owner_declaration.v1"]
    customer_owner: PrincipalRef

    @model_validator(mode="after")
    def _a_person(self) -> Self:
        if self.customer_owner.actor_kind != "HUMAN":
            raise ValueError("the owner at the customer is a person")
        return self


class IntegrationUse(SfxArtifactRecord):
    """One scenario's own, narrowly scoped use of a connection another scenario qualified."""

    SCHEMA_ID: ClassVar[str] = "sfx.integration_use.v1"

    schema_version: Literal["sfx.integration_use.v1"]
    inventory_ref: ArtifactVersionRef
    source_scenario_id: Identifier
    qualification_ref: ArtifactVersionRef
    system_id: Identifier
    operation_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    connection_ref: Identifier
    configuration_version: PositiveInt
    data_origin: DataOrigin

    @model_validator(mode="after")
    def _of_another_scenario(self) -> Self:
        if self.source_scenario_id == self.scenario_id:
            raise ValueError("a scenario does not reuse its own qualification")
        return self


class IntegrationUseApproval(SfxArtifactRecord):
    """A person's approval of exactly one use digest, backed by a decision binding."""

    SCHEMA_ID: ClassVar[str] = "sfx.integration_use_approval.v1"

    schema_version: Literal["sfx.integration_use_approval.v1"]
    use_ref: ArtifactVersionRef
    binding_id: Identifier
    decision_id: Identifier
    approver: PrincipalRef


class InterfaceItem(SfxContractModel):
    """One input a scenario needs or one output it produces, as its specification states it."""

    item_id: Identifier
    description: Annotated[str, bounded(1000)]


class RegisteredDeployment(SfxContractModel):
    deployment_id: Identifier
    environment_class: DeploymentEnvironment


class UsedIntegration(SfxContractModel):
    system_id: Identifier
    #: ``None`` when the inventory cannot be read; the register then names the gap.
    system_name: Annotated[str, bounded(200)] | None
    operation_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    connection_ref: Identifier
    configuration_version: PositiveInt
    basis: Literal["QUALIFIED_HERE", "REUSED"]
    reused_from_scenario_id: Identifier | None
    #: Whether a person's approval in this scenario covers the use.
    approved: bool
    connection_state: ConnectionState


class RegisteredScenario(SfxContractModel):
    """One version of a scenario. ``None`` means the records do not state it."""

    scenario_id: Identifier
    package_id: Identifier | None
    package_version: Annotated[str, bounded(64)] | None
    lifecycle_state: LifecycleState | None
    listing_state: ListingState | None
    retired: bool
    customer_owner: PrincipalRef | None
    needs: ArrayOf[InterfaceItem] | None
    produces: ArrayOf[InterfaceItem] | None
    deployments: ArrayOf[RegisteredDeployment]
    integrations: ArrayOf[UsedIntegration]


class RegisterGap(SfxContractModel):
    """A source record that is missing or unreadable, named in the scope of the caller only."""

    scenario_id: Identifier
    source: GapSource
    code: Identifier
    detail: Annotated[str, bounded(500)]


class CustomerScenarioRegister(SfxRecord):
    """CON-P-21. A view computed from stored records; it states no time, so a rebuild is byte equal."""

    SCHEMA_ID: ClassVar[str] = "sfx.customer_scenario_register.v1"

    schema_version: Literal["sfx.customer_scenario_register.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    complete: bool
    scenarios: ArrayOf[RegisteredScenario]
    gaps: ArrayOf[RegisterGap]

    @model_validator(mode="after")
    def _says_when_something_is_missing(self) -> Self:
        if self.complete == bool(self.gaps):
            raise ValueError("a register is complete exactly when it names no gap")
        return self
