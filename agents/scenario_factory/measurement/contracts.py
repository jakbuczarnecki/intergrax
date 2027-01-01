# © Artur Czarnecki. All rights reserved.

"""``MeasurementPlan``: how success is measured, stated before it is claimed (SFP-S10-04)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from ..contracts.base import (
    ArtifactVersionRef,
    PrincipalRef,
    SfxArtifactRecord,
    SfxContractModel,
    Timestamp,
    bounded,
    matching,
)

PlanText = Annotated[str, bounded(2000)]
DecimalText = Annotated[str, matching(r"^-?[0-9]{1,18}(\.[0-9]{1,9})?$")]


class MeasurementPeriod(SfxContractModel):
    start: Timestamp
    end: Timestamp

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if datetime.fromisoformat(self.start) >= datetime.fromisoformat(self.end):
            raise ValueError("sfx.measurement.period: the period ends after it starts")
        return self


class PlanTerms(SfxContractModel):
    """What the author of a plan states; every member is required."""

    metric: PlanText
    unit: Annotated[str, bounded(64)]
    baseline: DecimalText
    period: MeasurementPeriod
    source: PlanText
    calculation: PlanText
    owner: PrincipalRef


class MeasurementPlan(SfxArtifactRecord):
    """One version of the plan; a later version is a recorded change with its reason."""

    SCHEMA_ID: ClassVar[str] = "sfx.measurement_plan.v1"

    schema_version: Literal["sfx.measurement_plan.v1"]
    terms: PlanTerms
    change_reason: PlanText | None
    previous_ref: ArtifactVersionRef | None

    @model_validator(mode="after")
    def _a_change_states_why(self) -> Self:
        stated = (self.change_reason is not None, self.previous_ref is not None)
        if stated != (self.version > 1, self.version > 1):
            raise ValueError("sfx.measurement.change: a later version, and only it, states its reason and predecessor")
        if self.terms.owner.actor_kind != "HUMAN":
            raise ValueError("sfx.measurement.owner: a person owns the measurement")
        return self
