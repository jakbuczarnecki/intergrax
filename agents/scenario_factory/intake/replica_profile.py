# © Artur Czarnecki. All rights reserved.

"""What the replica generator is given: the schema and the declared distributions of a source.

A profile is a package object of one generation run. It holds shares, value bands and the excluded
combinations of class numbers; it holds no value of a text column and no row of the source.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from itertools import combinations

from .classification import FieldClassificationRecord
from .dataset import CellValue, Column, DataSet, DataTable, DecimalSeparator, ValueKind, date_of, decimal_of
from .errors import ExportRefused, IntakeRefusalCode
from .replica_contracts import (
    COMBINATION_SIZE,
    MAX_BANDS,
    MAX_KEPT_COLUMNS,
    MAX_ROWS,
    MIN_ROWS,
    RARE_BELOW,
    TOLERANCE_BP,
    Treatment,
)

#: Class numbers of a column: ``EMPTY`` an empty cell, ``OTHER`` the rare values of a category.
EMPTY = -1
OTHER = 0
_MAX_SCALE = 18


@dataclass(frozen=True, slots=True)
class ColumnProfile:
    column: Column
    treatment: Treatment
    cell_kind: ValueKind
    #: Rows of the source per class the generator may emit; rare classes are folded away.
    quota: dict[int, int]
    #: Rows of the source per class that is not rare; what the record declares and the check compares.
    declared: dict[int, int]
    #: Half-open value range of each band class (numbers, or month numbers for dates).
    bands: dict[int, tuple[Decimal, Decimal]]
    #: The replica values of a boolean column, by class number; booleans cannot be relabelled.
    literals: dict[int, str]


@dataclass(frozen=True, slots=True)
class TableProfile:
    name: str
    rows: int
    decimal_separator: DecimalSeparator
    columns: tuple[ColumnProfile, ...]
    #: Column positions and their classes that too few source rows have together.
    excluded: frozenset[tuple[tuple[int, ...], tuple[int, ...]]]


@dataclass(frozen=True, slots=True)
class Profile:
    tables: tuple[TableProfile, ...]
    #: Decimal places of generated numbers: two more than any source number has.
    scale: int
    date_shift_years: int


def profile_source(source: DataSet, classification: FieldClassificationRecord) -> Profile:
    for table in source.tables:
        _require_size(table)
    numbers: list[Decimal] = []
    years: list[int] = []
    for table in source.tables:
        for record in table.records:
            for value in record.values:
                number, day = decimal_of(value, table.decimal_separator), date_of(value)
                if number is not None:
                    numbers.append(number)
                if day is not None:
                    years.append(day.year)
    places = max((-int(number.as_tuple().exponent) for number in numbers), default=0)
    shift = 28 * ((max(years) - min(years)) // 28 + 1) if years else 0
    if places + 2 > _MAX_SCALE or (years and max(years) + shift > 9999):
        raise ExportRefused(
            IntakeRefusalCode.REPLICA_SOURCE_INVALID,
            what="numbers or dates are outside the range a replica can be made for",
            place="data set",
            action="round the numbers or correct the dates in the source",
        )
    tables = tuple(_table(table, classification, shift) for table in source.tables)
    return Profile(tables=tables, scale=places + 2, date_shift_years=shift)


def _require_size(table: DataTable) -> None:
    if len(table.records) < MIN_ROWS:
        raise ExportRefused(
            IntakeRefusalCode.REPLICA_SOURCE_TOO_SMALL,
            what=f"{len(table.records)} rows are fewer than the {MIN_ROWS} a replica needs",
            place=f"table {table.name!r}",
            action="provide a larger export; a smaller source gets no replica",
        )
    if len(table.records) > MAX_ROWS:
        raise ExportRefused(
            IntakeRefusalCode.REPLICA_SOURCE_INVALID,
            what=f"more than {MAX_ROWS} rows",
            place=f"table {table.name!r}",
            action="export a shorter period",
        )


def _too_rare(table: str, column: str | None, what: str) -> ExportRefused:
    place = f"table {table!r}" if column is None else f"table {table!r}, column {column!r}"
    return ExportRefused(
        IntakeRefusalCode.REPLICA_SOURCE_TOO_RARE,
        what=what,
        place=place,
        action="provide more rows of the same kind, or have a person classify the columns",
    )


def _table(table: DataTable, classification: FieldClassificationRecord, shift: int) -> TableProfile:
    columns: list[ColumnProfile] = []
    symbols: dict[int, list[int]] = {}
    for position, column in enumerate(table.columns):
        cells = [record.values[position] for record in table.records]
        if classification.is_personal(table.name, column.name):
            columns.append(ColumnProfile(column, "PLACEHOLDER", "TEXT", {}, {}, {}, {}))
            continue
        profile, classes = _column(table, column, cells, shift)
        folded = 0 if classes is None else len(classes) - sum(profile.declared.values())
        if folded * 10_000 > TOLERANCE_BP * len(cells):
            raise _too_rare(table.name, column.name, "rare values are too many to fold away within the tolerance")
        columns.append(profile)
        if classes is not None:
            symbols[position] = classes
    if not symbols:
        raise _too_rare(table.name, None, "no column is cleared as not personal, so no distribution may be kept")
    if len(symbols) > MAX_KEPT_COLUMNS:
        raise ExportRefused(
            IntakeRefusalCode.REPLICA_SOURCE_INVALID,
            what=f"more than {MAX_KEPT_COLUMNS} columns keep a distribution",
            place=f"table {table.name!r}",
            action="export only the columns the work needs",
        )
    excluded: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for size in range(2, COMBINATION_SIZE + 1):
        for positions in combinations(sorted(symbols), size):
            counts = Counter(zip(*(symbols[position] for position in positions), strict=True))
            excluded.update((positions, classes) for classes, count in counts.items() if count < RARE_BELOW)
    return TableProfile(table.name, len(table.records), table.decimal_separator, tuple(columns), frozenset(excluded))


def _column(
    table: DataTable, column: Column, cells: Sequence[CellValue], shift: int
) -> tuple[ColumnProfile, list[int] | None]:
    filled = [cell for cell in cells if cell.text]
    if not filled:
        return ColumnProfile(column, "EMPTY", "EMPTY", {EMPTY: len(cells)}, {}, {}, {}), None
    kinds: Counter[ValueKind] = Counter(cell.kind for cell in filled)
    kind = kinds.most_common(1)[0][0]
    keys = _ordinal(table, column, cells)
    if keys is not None:
        return _banded(table.name, column, kind, keys)
    return _categories(column, kind, cells)


def _ordinal(table: DataTable, column: Column, cells: Sequence[CellValue]) -> list[Decimal | None] | None:
    """Number or month number per row; ``None`` when the column is not numbers or dates throughout."""
    keys: list[Decimal | None] = []
    for cell in cells:
        if not cell.text:
            keys.append(None)
        elif column.column_type == "DECIMAL":
            number = decimal_of(cell, table.decimal_separator)
            if number is None:
                return None
            keys.append(number)
        elif column.column_type == "DATE":
            day = date_of(cell)
            if day is None:
                return None
            keys.append(Decimal(day.year * 12 + day.month - 1))
        else:
            return None
    return keys


def _banded(
    table: str, column: Column, kind: ValueKind, keys: list[Decimal | None]
) -> tuple[ColumnProfile, list[int] | None]:
    ordered = sorted(key for key in keys if key is not None)
    if len(ordered) < RARE_BELOW:
        raise _too_rare(table, column.name, "too few filled cells to state a distribution")
    if ordered[0] == ordered[-1]:
        # A constant is the value itself; it is not reproduced.
        return ColumnProfile(column, "PLACEHOLDER", "TEXT", {}, {}, {}, {}), None
    is_date = column.column_type == "DATE"
    target = max(RARE_BELOW, math.ceil(len(ordered) / MAX_BANDS))
    starts: list[Decimal] = [ordered[0]]
    size = 0
    for key, count in sorted(Counter(ordered).items()):
        if size >= target:
            starts.append(key)
            size = 0
        size += count
    if size * 2 < target and len(starts) > 1:
        starts.pop()
    classes = [EMPTY if key is None else sum(1 for start in starts if start <= key) for key in keys]
    # The outer edges are those of the k-th smallest and largest row, so no lone extreme is kept.
    low, high = ordered[RARE_BELOW - 1], ordered[-RARE_BELOW]
    if is_date:
        high += 1
    else:
        low, high = _rounded(low, ROUND_FLOOR), _rounded(high, ROUND_CEILING)
    edges = [low, *starts[1:], high]
    bands = {number: (edges[number - 1], edges[number]) for number in range(1, len(starts) + 1)}
    treatment: Treatment = "DATE" if is_date else "NUMBER"
    return _with_counts(column, treatment, kind, classes, bands, {}), classes


def _rounded(value: Decimal, direction: str) -> Decimal:
    if not value:
        return value
    step = Decimal(1).scaleb(value.adjusted() - 1)
    return (value / step).to_integral_value(rounding=direction) * step


def _categories(column: Column, kind: ValueKind, cells: Sequence[CellValue]) -> tuple[ColumnProfile, list[int]]:
    counts = Counter(cell.text for cell in cells if cell.text)
    frequent = sorted(
        (value for value, count in counts.items() if count >= RARE_BELOW),
        key=lambda value: (-counts[value], hashlib.sha256(value.encode("utf-8", "surrogatepass")).digest()),
    )
    boolean = column.column_type == "BOOLEAN"
    if not boolean and sum(counts[value] for value in frequent) * 2 < sum(counts.values()):
        # Mostly one-off values: free text. Only whether a cell is filled is kept.
        classes = [OTHER if cell.text else EMPTY for cell in cells]
        return _with_counts(column, "TOKEN", kind, classes, {}, {}), classes
    number = {value: rank for rank, value in enumerate(frequent, start=1)}
    classes = [EMPTY if not cell.text else number.get(cell.text, OTHER) for cell in cells]
    literals = {rank: value for value, rank in number.items()} if boolean else {}
    return _with_counts(column, "CATEGORY", kind, classes, {}, literals), classes


def _with_counts(
    column: Column,
    treatment: Treatment,
    kind: ValueKind,
    classes: list[int],
    bands: dict[int, tuple[Decimal, Decimal]],
    literals: dict[int, str],
) -> ColumnProfile:
    counts = Counter(classes)
    declared = {symbol: count for symbol, count in counts.items() if count >= RARE_BELOW}
    quota = dict(declared)
    folded = len(classes) - sum(declared.values())
    if folded:
        largest = max(sorted(declared), key=lambda symbol: declared[symbol])
        quota[largest] += folded
    return ColumnProfile(column, treatment, kind, quota, declared, bands, literals)
