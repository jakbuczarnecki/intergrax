# © Artur Czarnecki. All rights reserved.

"""``DiagnosisSchedule``: which approved version of a diagnostic scenario may be started, and how often."""

from __future__ import annotations

from typing import ClassVar, Literal, Self

from pydantic import model_validator

from ..contracts.base import (
    ArtifactVersionRef,
    CurrencyCode,
    Identifier,
    PackageIdentity,
    PositiveInt,
    SfxArtifactRecord,
    SfxContractModel,
)
from ..contracts.records import ScenarioApprovalRef


class DiagnosisLimits(SfxContractModel):
    """Checked before every start. The cost is reserved per start as declared; it is not a measured cost."""

    max_starts: PositiveInt
    window_seconds: PositiveInt
    cost_per_start_minor_units: PositiveInt
    cost_budget_minor_units: PositiveInt
    currency: CurrencyCode

    @model_validator(mode="after")
    def _one_start_fits(self) -> Self:
        if self.cost_budget_minor_units < self.cost_per_start_minor_units:
            raise ValueError("the cost budget is smaller than the cost of one start")
        return self


class DiagnosisSchedule(SfxArtifactRecord):
    """The starts themselves are those of the deployment (``StartPlan``); this states what they may run."""

    SCHEMA_ID: ClassVar[str] = "sfx.diagnosis_schedule.v1"

    schema_version: Literal["sfx.diagnosis_schedule.v1"]
    deployment_id: Identifier
    package: PackageIdentity
    qualification_ref: ArtifactVersionRef
    blueprint_ref: ArtifactVersionRef
    approval: ScenarioApprovalRef
    limits: DiagnosisLimits
