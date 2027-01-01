# © Artur Czarnecki. All rights reserved.

"""Measure a data set against declared thresholds and gate diagnosis on the result (SFP-S7-06).

Shares are rounded against the data: down for a lower limit, up for an upper limit.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from enum import StrEnum

from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.persistence import sfx_artifact_id

from .dataset import DataSet, DataTable, date_of
from .quality_contracts import (
    DATA_QUALITY_KIND,
    MAXIMUM_DIMENSIONS,
    DataQualityProfile,
    Dimension,
    PeriodThreshold,
    QualityMeasurement,
    QualityThresholds,
)


class DiagnosisRefusalCode(StrEnum):
    STALE_PROFILE = "sfx.quality.profile_of_other_data"
    NO_THRESHOLDS = "sfx.quality.no_thresholds"
    BELOW_THRESHOLD = "sfx.quality.below_threshold"


class DiagnosisBlocked(Exception):
    def __init__(self, code: DiagnosisRefusalCode, reasons: tuple[str, ...]) -> None:
        super().__init__(f"{code.value}: diagnosis is blocked" + "".join(f"\n- {reason}" for reason in reasons))
        self.code = code
        self.reasons = reasons


def _entry(
    dimension: Dimension, subject: str | None, threshold: int | None, result: tuple[int, int] | str
) -> QualityMeasurement:
    """``result`` is ``(part, whole)`` of a measured share, or why there is none."""
    value: int | None = None
    reason: str | None = None
    if isinstance(result, str):
        reason = result
    elif result[1] == 0:
        reason = "there is no row to measure"
    else:
        part, whole = result
        share = part * 10_000
        value = -(-share // whole) if dimension in MAXIMUM_DIMENSIONS else share // whole
    return QualityMeasurement(
        dimension=dimension,
        subject=subject,
        status="NOT_MEASURED" if value is None else "MEASURED",
        value_bp=value,
        not_measured_reason=reason,
        threshold_bp=threshold,
    )


def _cells(table: DataTable | None, columns: Sequence[str]) -> list[tuple[str, ...]] | str:
    """The stripped cell texts of ``columns``, or which of them the data does not have."""
    if table is None:
        return "the data set has no such table"
    indexes: list[int] = []
    for name in columns:
        index = table.column_index(name)
        if index is None:
            return f"the table has no column {name!r}"
        indexes.append(index)
    return [tuple(record.values[index].text.strip() for index in indexes) for record in table.records]


def _duplicates(data: DataSet, table: str, key_columns: tuple[str, ...]) -> tuple[int, int] | str:
    found = data.table(table)
    columns = key_columns or (() if found is None else tuple(column.name for column in found.columns))
    rows = _cells(found, columns)
    if isinstance(rows, str):
        return rows
    # A row with an empty key part has no key; completeness reports it.
    keys = [row for row in rows if not key_columns or all(row)]
    return len(keys) - len(set(keys)), len(keys)


def _joinability(data: DataSet, table: str, column: str, to_table: str, to_column: str) -> tuple[int, int] | str:
    left, right = _cells(data.table(table), (column,)), _cells(data.table(to_table), (to_column,))
    if isinstance(left, str):
        return left
    if isinstance(right, str):
        return right
    known = {row[0] for row in right} - {""}
    return sum(row[0] in known for row in left), len(left)


def _month(day: date) -> int:
    return day.year * 12 + day.month


def _period(data: DataSet, declared: PeriodThreshold) -> tuple[int, int] | str:
    table = data.table(declared.table)
    if table is None or (index := table.column_index(declared.column)) is None:
        return "the data set has no such table or column"
    if not table.records:
        return "there is no row to measure"
    start, end = date.fromisoformat(declared.start), date.fromisoformat(declared.end)
    months: set[int] = set()
    for record in table.records:
        value = record.values[index]
        if value.kind == "EMPTY":
            continue
        day = date_of(value)
        if day is None:
            return "the column holds values that are not ISO dates (YYYY-MM-DD)"
        if start <= day <= end:
            months.add(_month(day))
    return len(months), _month(end) - _month(start) + 1


def measure(data: DataSet, thresholds: QualityThresholds) -> tuple[QualityMeasurement, ...]:
    """Every column and table of the data and every declared check; the rest is not measured."""
    entries: list[QualityMeasurement] = []
    minimums = {(item.table, item.column): item.minimum_bp for item in thresholds.completeness}
    columns = [(table.name, column.name) for table in data.tables for column in table.columns]
    for table_name, column in dict.fromkeys([*columns, *minimums]):
        rows = _cells(data.table(table_name), (column,))
        result = rows if isinstance(rows, str) else (sum(bool(row[0]) for row in rows), len(rows))
        subject = f"{table_name}.{column}"
        entries.append(_entry("COMPLETENESS", subject, minimums.get((table_name, column)), result))
    limits = {(item.table, item.key_columns): item.maximum_bp for item in thresholds.duplicates}
    for table_name, keys in dict.fromkeys([*((table.name, ()) for table in data.tables), *limits]):
        dimension: Dimension = "KEY_DUPLICATES" if keys else "DUPLICATE_ROWS"
        subject = f"{table_name}.{'+'.join(keys)}" if keys else table_name
        entries.append(_entry(dimension, subject, limits.get((table_name, keys)), _duplicates(data, table_name, keys)))
    for join in thresholds.joins:
        subject = f"{join.table}.{join.column} -> {join.to_table}.{join.to_column}"
        result = _joinability(data, join.table, join.column, join.to_table, join.to_column)
        entries.append(_entry("JOINABILITY", subject, join.minimum_bp, result))
    for period in thresholds.periods:
        subject = f"{period.table}.{period.column} {period.start}..{period.end}"
        entries.append(_entry("PERIOD_COVERAGE", subject, period.minimum_bp, _period(data, period)))
    if not any(keys for _, keys in limits):
        entries.append(_entry("KEY_DUPLICATES", None, None, "no key was declared"))
    if not thresholds.joins:
        entries.append(_entry("JOINABILITY", None, None, "no join key was declared"))
    if not thresholds.periods:
        entries.append(_entry("PERIOD_COVERAGE", None, None, "no period was declared"))
    return tuple(entries)


def profile_data(
    data: DataSet,
    thresholds: QualityThresholds,
    *,
    work_item_id: str,
    scenario_id: str,
    version: int,
    created_at: str,
    created_by: PrincipalRef,
) -> DataQualityProfile:
    return DataQualityProfile.sealed(
        tenant_id=data.tenant_id,
        workspace_id=data.workspace_id,
        work_item_id=work_item_id,
        scenario_id=scenario_id,
        artifact_id=sfx_artifact_id(scenario_id, DATA_QUALITY_KIND),
        version=version,
        created_at=created_at,
        created_by=created_by,
        dataset_digest=data.digest,
        thresholds=thresholds,
        measurements=measure(data, thresholds),
    )


def require_diagnosable(profile: DataQualityProfile, data: DataSet) -> None:
    """Refuse diagnosis unless ``profile`` is of exactly ``data`` and every declared limit is met."""
    profile.verify_digest()
    same_data = (profile.tenant_id, profile.workspace_id, profile.dataset_digest) == (
        data.tenant_id,
        data.workspace_id,
        data.digest,
    )
    if not same_data or profile.measurements != measure(data, profile.thresholds):
        reason = "the profile does not describe this data set; profile the data again"
        raise DiagnosisBlocked(DiagnosisRefusalCode.STALE_PROFILE, (reason,))
    declared = [item for item in profile.measurements if item.threshold_bp is not None]
    if not declared:
        reason = "no threshold is declared; declare what the diagnosis needs from the data"
        raise DiagnosisBlocked(DiagnosisRefusalCode.NO_THRESHOLDS, (reason,))
    reasons: list[str] = []
    for item in declared:
        what = f"{item.dimension} of {item.subject}"
        limit = item.threshold_bp
        assert limit is not None
        if item.value_bp is None:
            reasons.append(f"{what} was not measured ({item.not_measured_reason})")
        elif item.dimension in MAXIMUM_DIMENSIONS and item.value_bp > limit:
            reasons.append(f"{what} is {item.value_bp} bp, above the declared maximum of {limit} bp")
        elif item.dimension not in MAXIMUM_DIMENSIONS and item.value_bp < limit:
            reasons.append(f"{what} is {item.value_bp} bp, below the declared minimum of {limit} bp")
    if reasons:
        raise DiagnosisBlocked(DiagnosisRefusalCode.BELOW_THRESHOLD, tuple(reasons))
