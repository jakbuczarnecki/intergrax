# © Artur Czarnecki. All rights reserved.

"""The only way from a data set to typed domain records: an approved mapping of that very schema."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Protocol

from agents.scenario_factory.contracts import ApprovalKind, PrincipalRef, ScenarioApprovalRef
from agents.scenario_factory.contracts.base import SfxArtifactRecord
from agents.scenario_factory.intake.dataset import (
    CellValue,
    DataRecord,
    DataSet,
    DataTable,
    SourcePointer,
    date_of,
    decimal_of,
)

from .domain_model import DomainField, FamilyDomainModel
from .mapping_errors import MappingRefusalCode, MappingRefused
from .semantic_mapping import FieldMapping, SemanticMapping, SourceTable, observed_tables

MAPPING_APPROVAL_KIND: ApprovalKind = "SEMANTIC_MAPPING_APPROVAL"
_BOOLEANS = {"true": True, "1": True, "false": False, "0": False}


class MappingApprovals(Protocol):
    """Satisfied by ``blueprint.ScenarioApprovalService``."""

    def require_valid(
        self,
        approval: ScenarioApprovalRef,
        artifact: SfxArtifactRecord,
        *,
        approval_kind: ApprovalKind,
        contributors: tuple[PrincipalRef, ...],
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class Money:
    amount: Decimal
    currency: str


@dataclass(frozen=True, slots=True)
class Quantity:
    amount: Decimal
    unit: str | None


MappedValue = str | bool | date | Decimal | Money | Quantity | None


@dataclass(frozen=True, slots=True)
class MappedRecord:
    pointer: SourcePointer
    values: tuple[tuple[str, MappedValue], ...]


@dataclass(frozen=True, slots=True)
class MappedDataSet:
    mapping_digest: str
    data_digest: str
    entities: tuple[tuple[str, tuple[MappedRecord, ...]], ...]


def _table_differences(expected: SourceTable, found: SourceTable) -> list[str]:
    where = f"table {expected.name!r}"
    old = {column.name: column for column in expected.columns}
    new = {column.name: column for column in found.columns}
    differences = [f"{where}: column {name!r} is gone" for name in old if name not in new]
    differences += [f"{where}: column {name!r} is new" for name in new if name not in old]
    for name in old.keys() & new.keys():
        before, now = old[name], new[name]
        if before.column_type != now.column_type:
            differences.append(f"{where}, column {name!r}: type was {before.column_type}, is {now.column_type}")
        if before.units != now.units:
            differences.append(f"{where}, column {name!r}: unit was {list(before.units)}, is {list(now.units)}")
    return differences


def schema_differences(mapping: SemanticMapping, data: DataSet) -> tuple[str, ...]:
    """Every difference between the approved source schema and the data, also new currencies."""
    expected = {table.name: table for table in mapping.source_tables}
    found = {table.name: table for table in observed_tables(data)}
    differences = [f"table {name!r} is gone" for name in expected if name not in found]
    differences += [f"table {name!r} is new" for name in found if name not in expected]
    for name in expected.keys() & found.keys():
        differences += _table_differences(expected[name], found[name])
    for item in mapping.field_mappings:
        table = data.table(item.table)
        index = None if table is None or item.unit_column is None else table.column_index(item.unit_column)
        if table is None or index is None:
            continue
        new = {record.values[index].text.strip() for record in table.records} - {"", *item.accepted_units}
        differences += [
            f"table {item.table!r}, column {item.unit_column!r}: unit {unit!r} is not approved" for unit in sorted(new)
        ]
    return tuple(sorted(set(differences)))


def _require_approved(
    mapping: SemanticMapping, approval: ScenarioApprovalRef | None, approvals: MappingApprovals
) -> None:
    if approval is None:
        raise MappingRefused(MappingRefusalCode.UNAPPROVED, "no approval of this mapping; a person approves it first")
    try:
        approvals.require_valid(approval, mapping, approval_kind=MAPPING_APPROVAL_KIND, contributors=())
    except ValueError as exc:
        raise MappingRefused(MappingRefusalCode.UNAPPROVED, f"the approval does not cover this mapping: {exc}") from exc


def _typed(field: DomainField, item: FieldMapping, table: DataTable, record: DataRecord) -> MappedValue:
    index = table.column_index(item.column)
    assert index is not None
    value: CellValue = record.values[index]
    if value.kind == "EMPTY":
        return None
    place = f"{record.pointer.describe()}, column {item.column!r}"
    if field.field_type in ("TEXT", "IDENTIFIER"):
        return value.text
    if field.field_type == "BOOLEAN" and value.kind != "FORMULA" and value.text.casefold() in _BOOLEANS:
        return _BOOLEANS[value.text.casefold()]
    if field.field_type == "DATE" and (day := date_of(value)) is not None:
        return day
    if field.field_type in ("DECIMAL", "QUANTITY", "MONEY"):
        number = decimal_of(value, table.decimal_separator)
        if number is not None:
            if field.field_type == "DECIMAL":
                return number
            unit = item.unit
            if item.unit_column is not None:
                position = table.column_index(item.unit_column)
                assert position is not None
                unit = record.values[position].text.strip() or None
            if field.field_type == "QUANTITY":
                return Quantity(number, unit)
            if unit is None:
                raise MappingRefused(MappingRefusalCode.VALUE_INVALID, f"money without a currency at {place}")
            return Money(number, unit)
    raise MappingRefused(MappingRefusalCode.VALUE_INVALID, f"not a {field.field_type} value at {place}")


def apply_mapping(
    data: DataSet,
    mapping: SemanticMapping,
    model: FamilyDomainModel,
    *,
    approval: ScenarioApprovalRef | None,
    approvals: MappingApprovals,
) -> MappedDataSet:
    """Typed records of ``data``, or a refusal: unapproved, drifted, incomplete or unreadable."""
    mapping.verify_digest()
    model.verify_digest()
    _require_approved(mapping, approval, approvals)
    if mapping.domain_model_ref != model.artifact_ref():
        raise MappingRefused(MappingRefusalCode.MODEL_MISMATCH, "the mapping was made for another domain model version")
    if (mapping.tenant_id, mapping.workspace_id) != (data.tenant_id, data.workspace_id):
        raise MappingRefused(MappingRefusalCode.MODEL_MISMATCH, "the data set belongs to another scope")
    differences = schema_differences(mapping, data)
    if differences:
        raise MappingRefused(MappingRefusalCode.SCHEMA_DRIFT, "the source changed since the approval", differences)
    by_target = {(item.entity_id, item.field_id): item for item in mapping.field_mappings}
    missing = tuple(
        f"{entity.entity_id}.{field.field_id}"
        for entity in model.entities
        for field in entity.fields
        if field.required and (entity.entity_id, field.field_id) not in by_target
    )
    if missing:
        raise MappingRefused(MappingRefusalCode.INCOMPLETE, "required fields are not mapped", missing)
    entities: list[tuple[str, tuple[MappedRecord, ...]]] = []
    for entity in model.entities:
        used = [
            (field, by_target[(entity.entity_id, field.field_id)])
            for field in entity.fields
            if (entity.entity_id, field.field_id) in by_target
        ]
        if not used:
            continue
        table = data.table(used[0][1].table)
        assert table is not None
        records = tuple(
            MappedRecord(
                record.pointer,
                tuple((field.field_id, _typed(field, item, table, record)) for field, item in used),
            )
            for record in table.records
        )
        entities.append((entity.entity_id, records))
    return MappedDataSet(mapping.canonical_digest, data.digest, tuple(entities))
