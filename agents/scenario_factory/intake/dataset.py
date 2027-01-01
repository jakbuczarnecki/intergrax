# © Artur Czarnecki. All rights reserved.

"""Normalised records of customer exports (SFP-S7-03): exact values, one pointer per record.

A data set holds customer content, so it is a package object and not a contract record: contract
records name it by :attr:`DataSet.digest`. Money and quantities are ``Decimal``, never ``float``.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
from typing import Literal

from agents.scenario_factory.canonical import canonical_digest

ValueKind = Literal["TEXT", "NUMBER", "DATE", "BOOLEAN", "FORMULA", "EMPTY"]
ColumnType = Literal["TEXT", "DECIMAL", "DATE", "BOOLEAN", "FORMULA", "EMPTY"]
DecimalSeparator = Literal[".", ","]

_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_PLAIN = {".": re.compile(r"-?[0-9]{1,30}(?:\.[0-9]{1,20})?"), ",": re.compile(r"-?[0-9]{1,30}(?:,[0-9]{1,20})?")}


@dataclass(frozen=True, slots=True)
class SourcePointer:
    """Where one record stands in the uploaded file."""

    source_id: str
    content_digest: str
    sheet: str | None = None
    row: int | None = None
    page: int | None = None
    element: str | None = None

    def describe(self) -> str:
        parts = [f"source {self.source_id!r}"]
        for name, value in (("sheet", self.sheet), ("page", self.page), ("row", self.row), ("element", self.element)):
            if value is not None:
                parts.append(f"{name} {value}")
        return ", ".join(parts)


@dataclass(frozen=True, slots=True)
class CellValue:
    """The value as the source writes it. A formula is text and is never evaluated."""

    text: str
    kind: ValueKind = "TEXT"


EMPTY_CELL = CellValue("", "EMPTY")


@dataclass(frozen=True, slots=True)
class DataRecord:
    pointer: SourcePointer
    values: tuple[CellValue, ...]


@dataclass(frozen=True, slots=True)
class Column:
    name: str
    column_type: ColumnType
    #: Units or currencies the source states for this column; empty when it states none.
    units: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DataTable:
    name: str
    columns: tuple[Column, ...]
    records: tuple[DataRecord, ...]
    decimal_separator: DecimalSeparator = "."

    def column_index(self, name: str) -> int | None:
        return next((index for index, column in enumerate(self.columns) if column.name == name), None)


@dataclass(frozen=True, slots=True)
class ColumnTotal:
    """Exact sum of one numeric column, per stated unit or currency."""

    table: str
    column: str
    unit: str | None
    total: Decimal
    count: int


@dataclass(frozen=True, slots=True)
class DataSet:
    tenant_id: str
    workspace_id: str
    mission_id: str
    tables: tuple[DataTable, ...]
    totals: tuple[ColumnTotal, ...]
    digest: str

    @classmethod
    def sealed(
        cls,
        *,
        tenant_id: str,
        workspace_id: str,
        mission_id: str,
        tables: tuple[DataTable, ...],
        totals: tuple[ColumnTotal, ...],
    ) -> DataSet:
        body = {
            "tenant_id": tenant_id,
            "workspace_id": workspace_id,
            "mission_id": mission_id,
            "tables": [asdict(table) for table in tables],
        }
        return cls(tenant_id, workspace_id, mission_id, tables, totals, canonical_digest(body))

    def table(self, name: str) -> DataTable | None:
        return next((table for table in self.tables if table.name == name), None)


def decimal_of(value: CellValue, separator: DecimalSeparator) -> Decimal | None:
    """The exact number of a cell, or ``None`` when it is not a plain number."""
    if value.kind == "NUMBER":
        separator = "."
    elif value.kind != "TEXT":
        return None
    if _PLAIN[separator].fullmatch(value.text) is None:
        return None
    return Decimal(value.text.replace(",", "."))


def date_of(value: CellValue) -> date | None:
    """An ISO 8601 calendar date, or ``None``; other spellings are ambiguous and are not guessed."""
    if value.kind not in ("TEXT", "DATE") or _ISO_DATE.fullmatch(value.text) is None:
        return None
    try:
        return date.fromisoformat(value.text)
    except ValueError:
        return None
