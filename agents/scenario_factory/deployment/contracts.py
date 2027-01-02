# © Artur Czarnecki. All rights reserved.

"""``DeploymentRecord`` (CON-P-16) and what it refers to: what runs where, its way back and its starts."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import SerializerFunctionWrapHandler, model_serializer, model_validator

from ..contracts.base import (
    ArrayOf,
    ArtifactVersionRef,
    Identifier,
    PackageIdentity,
    PositiveInt,
    PrincipalRef,
    SfxArtifactRecord,
    SfxContractModel,
    Timestamp,
    sorted_set,
)

#: The classes of the Release 2 specification (1.8.2). Only ``LAB`` can be composed before OD-P-05.
DeploymentEnvironment = Literal["LAB", "CUSTOMER_SANDBOX", "SHADOW", "PILOT", "PRODUCTION"]
AdmissionKind = Literal["TEST", "ADMISSION"]
TriggerKind = Literal["SCHEDULE", "EVENT", "PERSON"]


class AdmissionDecisionView(SfxContractModel):
    """What the factory reads of an admission decision. It is issued elsewhere; the factory builds none."""

    decision_id: Identifier
    kind: AdmissionKind
    issued_by: PrincipalRef
    tenant_id: Identifier
    environment_class: DeploymentEnvironment
    package: PackageIdentity
    issued_at: Timestamp
    expires_at: Timestamp
    revoked: bool


class AdmissionUse(SfxContractModel):
    """The decision a record was made under; it is read again before every composition and start."""

    decision_id: Identifier
    kind: AdmissionKind
    issued_by: PrincipalRef
    expires_at: Timestamp


class RollbackTarget(SfxContractModel):
    """The version to go back to, by digest, with the decision that admits it."""

    package: PackageIdentity
    decision_id: Identifier


class ScheduleSpec(SfxContractModel):
    """Fields of the platform ``RecurrenceRule``; exactly one of the two forms."""

    rule_id: Identifier
    interval_seconds: PositiveInt | None
    cron: str | None
    timezone: Identifier
    start_at: Timestamp

    @model_validator(mode="after")
    def _one_form(self) -> Self:
        if (self.interval_seconds is None) == (self.cron is None):
            raise ValueError("give exactly one of interval_seconds or cron")
        return self


class StartPlan(SfxContractModel):
    """What may start the scenario."""

    schedule: ScheduleSpec | None
    event_types: Annotated[ArrayOf[Identifier], sorted_set()]
    person: bool

    @model_validator(mode="after")
    def _something_starts_it(self) -> Self:
        if self.schedule is None and not self.event_types and not self.person:
            raise ValueError("name at least one way to start: schedule, event_types or person")
        return self


class DeploymentRecord(SfxArtifactRecord):
    """CON-P-16. One composed version of a scenario in one tenant and environment."""

    SCHEMA_ID: ClassVar[str] = "sfx.deployment_record.v1"

    schema_version: Literal["sfx.deployment_record.v1"]
    deployment_id: Identifier
    environment_class: DeploymentEnvironment
    package: PackageIdentity
    admission: AdmissionUse
    rollback: RollbackTarget
    start: StartPlan
    #: The approved measurement plan of the launch (SFP-S10-04); absent in records made before it.
    measurement_plan: ArtifactVersionRef | None = None

    @model_serializer(mode="wrap")
    def _omit_no_plan(self, handler: SerializerFunctionWrapHandler):
        # A record made before the plan existed keeps its canonical bytes.
        data = handler(self)
        if self.measurement_plan is None:
            data.pop("measurement_plan", None)
        return data

    @model_validator(mode="after")
    def _honest(self) -> Self:
        if self.rollback.package.package_checksum == self.package.package_checksum:
            raise ValueError("the rollback target is another version than the deployed one")
        if self.admission.kind == "TEST" and self.environment_class != "LAB":
            raise ValueError("a test decision admits nothing outside LAB")
        return self
