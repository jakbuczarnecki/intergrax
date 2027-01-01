# © Artur Czarnecki. All rights reserved.

"""Limits of one export and the shared building of a table from a header and rows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .dataset import Column, ColumnType, DataRecord, DataTable, DecimalSeparator, date_of, decimal_of
from .errors import ExportRefused, IntakeRefusalCode

_MAX_UNIT = 12


@dataclass(frozen=True, slots=True)
class ExportLimits:
    """Structure limits; the byte limits are the screening limits of the intake service."""

    max_rows: int = 50_000
    max_columns: int = 200
    max_cell_chars: int = 10_000
    max_sheets: int = 20
    max_pages: int = 200
    max_xml_elements: int = 200_000
    max_xml_depth: int = 40


def limit_refusal(what: str, place: str) -> ExportRefused:
    return ExportRefused(
        IntakeRefusalCode.EXPORT_LIMIT, what=what, place=place, action="split the export into smaller files"
    )


def malformed(what: str, place: str, action: str = "export the file again from the source system") -> ExportRefused:
    return ExportRefused(IntakeRefusalCode.EXPORT_MALFORMED, what=what, place=place, action=action)


def header_names(cells: Sequence[str], place: str, limits: ExportLimits) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """``(name, units)`` per header cell; a unit is stated as ``name [unit]``."""
    if len(cells) > limits.max_columns:
        raise limit_refusal("too many columns", place)
    found: list[tuple[str, tuple[str, ...]]] = []
    for position, cell in enumerate(cells, start=1):
        name, units = cell.strip(), ()
        if name.endswith("]") and "[" in name:
            head, _, unit = name[:-1].rpartition("[")
            if head.strip() and 0 < len(unit.strip()) <= _MAX_UNIT:
                name, units = head.strip(), (unit.strip(),)
        if not name or len(name) > limits.max_cell_chars:
            raise malformed(f"column {position} has no usable name", place, "give every column a header")
        if any(name == other for other, _ in found):
            raise malformed(f"column name of column {position} is repeated", place, "make the headers unique")
        found.append((name, units))
    return tuple(found)


def _column_type(records: Sequence[DataRecord], index: int, separator: DecimalSeparator) -> ColumnType:
    values = [record.values[index] for record in records if record.values[index].kind != "EMPTY"]
    if not values:
        return "EMPTY"
    if any(value.kind == "FORMULA" for value in values):
        return "FORMULA"
    if all(value.kind == "BOOLEAN" for value in values):
        return "BOOLEAN"
    if all(decimal_of(value, separator) is not None for value in values):
        return "DECIMAL"
    if all(date_of(value) is not None for value in values):
        return "DATE"
    return "TEXT"


def build_table(
    name: str,
    header: Sequence[tuple[str, tuple[str, ...]]],
    records: Sequence[DataRecord],
    separator: DecimalSeparator = ".",
) -> DataTable:
    columns = tuple(
        Column(column, _column_type(records, index, separator), units) for index, (column, units) in enumerate(header)
    )
    return DataTable(name, columns, tuple(records), separator)
