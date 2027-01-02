# © Artur Czarnecki. All rights reserved.

"""``IncidentRecord``: why a deployment was suspended, by whom, what it hit and the digests of the evidence.

It holds identifiers, codes, times and digests and no content: the deletion rule of the data plane
erases the evidence bytes as it would without an incident, and the digests stay.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from ..contracts.base import (
    ArrayOf,
    Digest,
    Identifier,
    PackageIdentity,
    PrincipalRef,
    SfxArtifactRecord,
    SfxContractModel,
    Timestamp,
    sorted_set,
)

AffectedRunState = Literal["QUEUED", "STARTED", "DONE", "FAILED", "REFUSED", "NOT_RUN", "OUTCOME_UNKNOWN"]
AffectedWriteState = Literal["IN_PROGRESS", "DONE", "REFUSED", "OUTCOME_UNKNOWN"]


class IncidentEvidence(SfxContractModel):
    evidence_id: Identifier
    digest: Digest


class AffectedRun(SfxContractModel):
    run_key: Identifier
    deployment_id: Identifier
    state: AffectedRunState


class AffectedWrite(SfxContractModel):
    attempt_id: Identifier
    idempotency_key: Digest
    state: AffectedWriteState


class Resumption(SfxContractModel):
    """The separate decision of a person to let the deployment run again."""

    resumed_by: PrincipalRef
    resumed_at: Timestamp
    reason_code: Identifier

    @model_validator(mode="after")
    def _a_person(self) -> Self:
        if self.resumed_by.actor_kind != "HUMAN":
            raise ValueError("only a person resumes")
        return self


class IncidentRecord(SfxArtifactRecord):
    """One suspension and what it hit. Later versions add what became known; none removes it."""

    SCHEMA_ID: ClassVar[str] = "sfx.incident_record.v1"

    schema_version: Literal["sfx.incident_record.v1"]
    incident_id: Identifier
    deployment_id: Identifier
    package: PackageIdentity
    cause_code: Identifier
    suspended_at: Timestamp
    suspended_by: PrincipalRef
    #: From the request until the stored state was read back as suspended; null when not measured.
    confirmed_after_ms: int | None
    limit_ms: int
    runs: Annotated[ArrayOf[AffectedRun], sorted_set("run_key")]
    writes: Annotated[ArrayOf[AffectedWrite], sorted_set("attempt_id")]
    #: Scenarios that use this one, directly or indirectly; null when the links could not be read.
    dependents: Annotated[ArrayOf[Identifier], sorted_set()] | None = None
    evidence: Annotated[ArrayOf[IncidentEvidence], sorted_set("evidence_id")]
    resumption: Resumption | None
