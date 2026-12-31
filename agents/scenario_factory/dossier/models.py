# © Artur Czarnecki. All rights reserved.

"""Request and outcome of dossier assembly."""

from __future__ import annotations

from typing import ClassVar, Literal

from ..contracts import (
    ArrayOf,
    ArtifactVersionRef,
    Identifier,
    ScenarioAdmissionDossier,
    SfxContractModel,
    SfxRecord,
)


class DossierRequest(SfxRecord):
    """Which recorded artifacts to assemble. It carries references only, never content."""

    SCHEMA_ID: ClassVar[str] = "sfx.dossier_request.v1"

    schema_version: Literal["sfx.dossier_request.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    scenario_id: Identifier
    engineering_job_ref: ArtifactVersionRef | None
    integration_plan_ref: ArtifactVersionRef | None
    qualification_record_refs: ArrayOf[ArtifactVersionRef]
    mission_id: Identifier | None
    candidate_id: Identifier | None
    run_id: Identifier | None
    #: Soft inputs by reference: run and value reports (SFS-W2-11). No record kind carries adversarial
    #: results, so any reference to them is refused and the dossier states that they are absent.
    report_refs: ArrayOf[ArtifactVersionRef]
    adversarial_result_refs: ArrayOf[ArtifactVersionRef]


class MissingPart(SfxContractModel):
    part: str
    reason: str


class DossierAssembly(SfxContractModel):
    """``dossier`` exists only when nothing is missing."""

    dossier: ScenarioAdmissionDossier | None
    missing: ArrayOf[MissingPart]

    @property
    def complete(self) -> bool:
        return self.dossier is not None and not self.missing
