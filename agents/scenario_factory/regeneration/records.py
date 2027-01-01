# © Artur Czarnecki. All rights reserved.

"""CON-P-20 ``RegenerationComparisonRecord`` (SFP-S15-03).

One artifact per scenario. Its ``frozen`` block is written before the first generating run and
never changes after it; ``criteria_digest`` is the digest of that block and every run names it.
Later versions only add what happened to the runs. A value that was not recorded says so; it is
never zero and never estimated.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Final, Literal, Self

from pydantic import model_validator

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import (
    ArrayOf,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    NonNegativeInt,
    PositiveInt,
    PrincipalRef,
    SfxContractModel,
    Slug,
    Timestamp,
)
from agents.scenario_factory.contracts.base import SfxArtifactRecord, bounded, sorted_set
from agents.scenario_factory.evaluation.contracts import CriterionVerdict

TIME: Final = "time"
COST: Final = "cost"
INTERVENTIONS: Final = "interventions"
BASE_MEASURES: Final = frozenset({TIME, COST, INTERVENTIONS})

PathText = Annotated[str, bounded(1000)]


class Measurement(SfxContractModel):
    measure_id: Slug
    status: Literal["RECORDED", "NOT_RECORDED"]
    value: NonNegativeInt | None
    unit: Identifier | None
    #: Where the value was recorded; without it there is no value.
    evidence_ref: Identifier | None

    @model_validator(mode="after")
    def _a_value_is_recorded_or_absent(self) -> Self:
        given = (self.value is not None, self.unit is not None, self.evidence_ref is not None)
        if given != (self.status == "RECORDED",) * 3:
            raise ValueError("a recorded value has a unit and evidence; a value not recorded has none of them")
        return self

    @classmethod
    def recorded(cls, measure_id: str, value: int, unit: str, evidence_ref: str) -> Measurement:
        return cls(measure_id=measure_id, status="RECORDED", value=value, unit=unit, evidence_ref=evidence_ref)

    @classmethod
    def not_recorded(cls, measure_id: str) -> Measurement:
        return cls(measure_id=measure_id, status="NOT_RECORDED", value=None, unit=None, evidence_ref=None)


class FrozenCriterion(SfxContractModel):
    criterion_id: Identifier
    statement: Annotated[str, bounded(2000)]


class FrozenData(SfxContractModel):
    data_id: Identifier
    content_digest: Digest


class FrozenMeasure(SfxContractModel):
    measure_id: Slug
    unit: Identifier
    description: Annotated[str, bounded(2000)]


class FrozenExpectations(SfxContractModel):
    """What the result is judged against, written by a party that neither built nor generates it."""

    scenario_name: Slug
    scenario_path: PathText
    criteria: Annotated[NonEmptyArrayOf[FrozenCriterion], sorted_set("criterion_id")]
    data: Annotated[NonEmptyArrayOf[FrozenData], sorted_set("data_id")]
    measures: Annotated[ArrayOf[FrozenMeasure], sorted_set("measure_id")]
    #: Repository folders and files that hold the hand-built version; a generating run reads none.
    hidden_paths: Annotated[NonEmptyArrayOf[PathText], sorted_set()]
    #: Time, cost and interventions of the hand-built version, as far as they were recorded.
    hand_built: Annotated[NonEmptyArrayOf[Measurement], sorted_set("measure_id")]
    hand_built_by: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    authored_by: PrincipalRef
    frozen_at: Timestamp

    @model_validator(mode="after")
    def _author_and_measures(self) -> Self:
        if self.authored_by.principal_id in self.hand_built_by:
            raise ValueError("the author of the criteria did not build the scenario")
        if {item.measure_id for item in self.hand_built} != BASE_MEASURES:
            raise ValueError("the hand-built version states time, cost and interventions, recorded or not")
        if BASE_MEASURES & {item.measure_id for item in self.measures}:
            raise ValueError("time, cost and interventions are always measured and are not declared again")
        return self


class RefusedRead(SfxContractModel):
    path: PathText
    reason: Literal["HAND_BUILT", "OUTSIDE_TREE"]
    first_at: Timestamp
    attempts: PositiveInt


class GenerationRun(SfxContractModel):
    run_id: Identifier
    generator: PrincipalRef
    criteria_digest: Digest
    started_at: Timestamp
    finished_at: Timestamp | None = None
    #: Empty until the run finished; then every base and declared measure, recorded or not.
    measures: Annotated[ArrayOf[Measurement], sorted_set("measure_id")] = ()
    refused_reads: Annotated[ArrayOf[RefusedRead], sorted_set("path")] = ()
    judged_by: PrincipalRef | None = None
    results: Annotated[ArrayOf[CriterionVerdict], sorted_set("criterion_id")] = ()


class RegenerationComparisonRecord(SfxArtifactRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.regeneration_comparison_record.v1"

    schema_version: Literal["sfx.regeneration_comparison_record.v1"]
    frozen: FrozenExpectations
    criteria_digest: Digest
    runs: ArrayOf[GenerationRun]

    @model_validator(mode="after")
    def _runs_are_bound_to_the_frozen_block(self) -> Self:
        if canonical_digest(self.frozen) != self.criteria_digest:
            raise ValueError("criteria_digest is not the digest of the frozen block")
        if len({run.run_id for run in self.runs}) != len(self.runs):
            raise ValueError("run ids must be unique")
        criteria = {item.criterion_id for item in self.frozen.criteria}
        expected = BASE_MEASURES | {item.measure_id for item in self.frozen.measures}
        for run in self.runs:
            if run.criteria_digest != self.criteria_digest or run.started_at < self.frozen.frozen_at:
                raise ValueError("a run starts after the freeze and names the frozen criteria")
            if run.generator.principal_id == self.frozen.authored_by.principal_id:
                raise ValueError("the author of the criteria does not generate the scenario")
            if (run.finished_at is None) != (not run.measures):
                raise ValueError("a finished run has its measures")
            if run.measures and {item.measure_id for item in run.measures} != expected:
                raise ValueError("a finished run states every measure, recorded or not")
            if (run.judged_by is None) != (not run.results):
                raise ValueError("results have a judge")
            if run.judged_by is not None:
                if run.finished_at is None or run.judged_by.principal_id == run.generator.principal_id:
                    raise ValueError("a finished run is judged by someone who did not generate it")
                if {item.criterion_id for item in run.results} != criteria:
                    raise ValueError("every frozen criterion has a result")
        return self
