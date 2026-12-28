# © Artur Czarnecki. All rights reserved.

"""The verdict of every specification validation, so that first-pass validity can be counted.

One append-only artifact per scenario: version 1 is the first attempt. An invalid draft is
never stored as a specification; only its version, the verdict and the issue codes are.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import model_validator

from agents.scenario_factory.contracts import ArrayOf, Digest, PositiveInt, SfxArtifactRecord
from agents.scenario_factory.contracts.base import SfxContractModel, bounded
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import SPECIFICATION_VALIDATION_KIND


class SpecificationFinding(SfxContractModel):
    #: RFC 6901 pointer into the draft; empty is the whole document.
    pointer: Annotated[str, bounded(512, min_length=0)]
    code: Annotated[str, bounded(128)]


class SpecificationValidationRecord(SfxArtifactRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.specification_validation.v1"

    schema_version: Literal["sfx.specification_validation.v1"]
    specification_version: PositiveInt
    result: Literal["VALID", "INVALID"]
    findings: ArrayOf[SpecificationFinding]
    specification_digest: Digest | None

    @model_validator(mode="after")
    def _is_one_verdict(self) -> SpecificationValidationRecord:
        valid = self.result == "VALID"
        if valid == bool(self.findings) or valid != (self.specification_digest is not None):
            raise ValueError("a valid draft has a digest and no finding; an invalid one has findings and no digest")
        return self


def validation_artifact_id(scenario_id: str) -> str:
    return sfx_artifact_id(scenario_id, SPECIFICATION_VALIDATION_KIND)


def validation_history(
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str
) -> tuple[SpecificationValidationRecord, ...]:
    """Every recorded verdict of the scenario in the order of the attempts."""
    return records.history(scope, validation_artifact_id(scenario_id), SpecificationValidationRecord)
