# © Artur Czarnecki. All rights reserved.

"""CON-P-04 ``DataQualityProfile`` (SFP-S7-06): declared thresholds and measurements of one data set.

The record names tables and columns and holds shares in basis points; it holds no cell value.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from agents.scenario_factory.contracts import NonEmptyArrayOf, SfxContractModel
from agents.scenario_factory.contracts.base import (
    ArrayOf,
    BasisPoints,
    Digest,
    SfxArtifactRecord,
    bounded,
)

DATA_QUALITY_KIND = "data-quality-profile"

Name = Annotated[str, bounded(10_000)]
IsoDate = Annotated[str, bounded(10, min_length=10)]
Dimension = Literal["COMPLETENESS", "DUPLICATE_ROWS", "KEY_DUPLICATES", "JOINABILITY", "PERIOD_COVERAGE"]
#: Dimensions whose threshold is an upper limit; every other threshold is a lower limit.
MAXIMUM_DIMENSIONS: frozenset[Dimension] = frozenset({"DUPLICATE_ROWS", "KEY_DUPLICATES"})


class CompletenessThreshold(SfxContractModel):
    table: Name
    column: Name
    minimum_bp: BasisPoints


class DuplicateThreshold(SfxContractModel):
    """Without ``key_columns`` whole rows are compared."""

    table: Name
    key_columns: ArrayOf[Name] = ()
    maximum_bp: BasisPoints


class JoinThreshold(SfxContractModel):
    """The share of rows of ``table`` whose ``column`` is found in ``to_table.to_column``."""

    table: Name
    column: Name
    to_table: Name
    to_column: Name
    minimum_bp: BasisPoints


class PeriodThreshold(SfxContractModel):
    """The share of calendar months of ``start``..``end`` that hold at least one row."""

    table: Name
    column: Name
    start: IsoDate
    end: IsoDate
    minimum_bp: BasisPoints

    @model_validator(mode="after")
    def _ordered_dates(self) -> Self:
        if date.fromisoformat(self.start) > date.fromisoformat(self.end):
            raise ValueError("the period starts after it ends")
        return self


class QualityThresholds(SfxContractModel):
    completeness: ArrayOf[CompletenessThreshold] = ()
    duplicates: ArrayOf[DuplicateThreshold] = ()
    joins: ArrayOf[JoinThreshold] = ()
    periods: ArrayOf[PeriodThreshold] = ()

    @model_validator(mode="after")
    def _one_limit_each(self) -> Self:
        """A second limit on the same subject would silently replace the first."""
        if len({(item.table, item.column) for item in self.completeness}) != len(self.completeness) or len(
            {(item.table, item.key_columns) for item in self.duplicates}
        ) != len(self.duplicates):
            raise ValueError("declare one threshold per column and per table key")
        return self


class QualityMeasurement(SfxContractModel):
    dimension: Dimension
    #: ``table``, ``table.column`` or ``table.column -> table.column``; ``None`` when nothing was declared.
    subject: Name | None
    status: Literal["MEASURED", "NOT_MEASURED"]
    value_bp: BasisPoints | None
    not_measured_reason: Name | None
    threshold_bp: BasisPoints | None

    @model_validator(mode="after")
    def _value_or_reason(self) -> Self:
        measured = self.status == "MEASURED"
        if measured != (self.value_bp is not None) or measured == (self.not_measured_reason is not None):
            raise ValueError("a measured value has a number; a value not measured has a reason and no number")
        return self


class DataQualityProfile(SfxArtifactRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.data_quality_profile.v1"

    schema_version: Literal["sfx.data_quality_profile.v1"]
    dataset_digest: Digest
    thresholds: QualityThresholds
    measurements: NonEmptyArrayOf[QualityMeasurement]
