# © Artur Czarnecki. All rights reserved.

"""The result that is handed over and what one receiver did with it (SFP-S16-04).

Neither record has a field for an approval, a right or a credential, and both refuse unknown
fields (HP-9). A receipt states no proof level of its own: it is read from the result (HP-2).
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from ..contracts.base import (
    ArrayOf,
    ArtifactVersionRef,
    Digest,
    Identifier,
    SfxArtifactRecord,
    SfxContractModel,
    Timestamp,
    bounded,
    sorted_set,
)
from ..proof_level import ProofLevel

Reason = Annotated[str, bounded(1000)]
Outcome = Literal["ACCEPTED", "LATE", "MISSING", "WITHDRAWN", "SOURCE_DELETED", "WAITING"]


class ProcessingKey(SfxContractModel):
    """The processing whose customer data the result holds; the bytes stay in its scope."""

    work_item_id: Identifier
    scenario_id: Identifier
    processing_id: Identifier


class ScenarioResult(SfxArtifactRecord):
    """One version of one result of a source scenario; ``WITHDRAWN`` is the last word on old versions."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_result.v1"

    schema_version: Literal["sfx.scenario_result.v1"]
    output_id: Identifier
    result_key: Identifier
    state: Literal["PUBLISHED", "WITHDRAWN"]
    content_digest: Digest
    media_type: Annotated[str, bounded(200)]
    data_origin: Literal["SYNTHETIC", "CUSTOMER"]
    simulated: bool
    processing: ProcessingKey | None
    proof_level: ProofLevel | None
    evidence_refs: Annotated[ArrayOf[str], sorted_set()]
    #: The results of other scenarios this one was made from.
    upstream: Annotated[ArrayOf[ArtifactVersionRef], sorted_set("artifact_id", "version")]
    specification_ref: ArtifactVersionRef
    withdrawn_versions: Annotated[ArrayOf[int], sorted_set()]
    withdrawal_reason: Reason | None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.data_origin == "CUSTOMER" and self.processing is None:
            raise ValueError("customer data is held in the scope of a processing; name it")
        if self.data_origin == "SYNTHETIC" and not self.simulated:
            raise ValueError("a result of synthetic data is simulated")
        if (self.state == "WITHDRAWN") != (self.withdrawal_reason is not None):
            raise ValueError("a withdrawal states its reason; a published result has none")
        return self


class StepUse(SfxContractModel):
    run_id: Identifier
    step_id: Identifier
    result_version: int


class StepEffect(SfxContractModel):
    run_id: Identifier
    step_id: Identifier
    effect_ref: Identifier
    description: Reason


class ResultReceipt(SfxArtifactRecord):
    """What one receiver got of one result key, what used it and what became of it."""

    SCHEMA_ID: ClassVar[str] = "sfx.result_receipt.v1"

    schema_version: Literal["sfx.result_receipt.v1"]
    source_scenario_id: Identifier
    output_id: Identifier
    result_key: Identifier
    outcome: Outcome
    reason: Reason | None
    result_ref: ArtifactVersionRef | None
    needed_by: Timestamp | None
    repeated: int
    steps: Annotated[ArrayOf[StepUse], sorted_set("run_id", "step_id")]
    effects: Annotated[ArrayOf[StepEffect], sorted_set("run_id", "step_id", "effect_ref")]
