# © Artur Czarnecki. All rights reserved.

"""Replica rows from a profile alone: the generator never receives the source data set."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from .dataset import EMPTY_CELL, CellValue, ColumnTotal, DataRecord, DataTable, SourcePointer, decimal_of
from .replica_profile import EMPTY, Profile, TableProfile

SOURCE_ID = "synthetic-replica"
_SWAPS_PER_ROW = 100


def label(table: int, column: int, symbol: int) -> str:
    return f"syn-t{table}-c{column}-{symbol}"


@dataclass(frozen=True, slots=True)
class Generated:
    tables: tuple[DataTable, ...]
    #: Per table and column position: how many rows were given each class.
    counts: tuple[tuple[Counter[int], ...], ...]


def generate_tables(profile: Profile, source_digest: str, seed: int) -> Generated | str:
    """The tables, or the name of a table no row set without excluded combinations was found for."""
    chance = random.Random(seed)
    tables: list[DataTable] = []
    counts: list[tuple[Counter[int], ...]] = []
    for number, table in enumerate(profile.tables, start=1):
        rows = _assemble(table, chance)
        if rows is None:
            return table.name
        records = tuple(
            DataRecord(
                pointer=SourcePointer(source_id=SOURCE_ID, content_digest=source_digest, row=row_number),
                values=tuple(
                    _cell(profile, table, number, position, row.get(position), row_number, chance)
                    for position in range(len(table.columns))
                ),
            )
            for row_number, row in enumerate(rows, start=1)
        )
        columns = tuple(item.column for item in table.columns)
        tables.append(DataTable(table.name, columns, records, table.decimal_separator))
        counts.append(tuple(Counter(row[index] for row in rows if index in row) for index in range(len(columns))))
    return Generated(tuple(tables), tuple(counts))


def _assemble(table: TableProfile, chance: random.Random) -> list[dict[int, int]] | None:
    """Classes per row: exactly the declared counts per column, no excluded combination in any row.

    Each column is shuffled on its own; rows that hold an excluded combination are then repaired by
    swapping one class with another row, so the counts per column never change.
    """
    positions = [index for index, item in enumerate(table.columns) if item.quota]
    columns: dict[int, list[int]] = {}
    for position in positions:
        columns[position] = [
            symbol for symbol, count in sorted(table.columns[position].quota.items()) for _ in range(count)
        ]
        chance.shuffle(columns[position])
    rows = [{position: columns[position][index] for position in positions} for index in range(table.rows)]
    held = sorted({positions for positions, _ in table.excluded})
    faults = [_faults(table, held, row) for row in rows]
    bad = [index for index, count in enumerate(faults) if count]
    for _ in range(_SWAPS_PER_ROW * table.rows):
        if not bad:
            return rows
        first = chance.choice(bad)
        second = chance.randrange(table.rows)
        position = chance.choice(positions)
        one, other = rows[first], rows[second]
        if one[position] == other[position]:
            continue
        one[position], other[position] = other[position], one[position]
        after = _faults(table, held, one), _faults(table, held, other)
        if sum(after) > faults[first] + faults[second]:
            one[position], other[position] = other[position], one[position]
            continue
        for index, count in zip((first, second), after, strict=True):
            if bool(count) != bool(faults[index]):
                (bad.append if count else bad.remove)(index)
            faults[index] = count
    return None if bad else rows


def _faults(table: TableProfile, held: list[tuple[int, ...]], row: dict[int, int]) -> int:
    return sum((positions, tuple(row[index] for index in positions)) in table.excluded for positions in held)


def _cell(
    profile: Profile,
    table: TableProfile,
    table_number: int,
    position: int,
    symbol: int | None,
    row: int,
    chance: random.Random,
) -> CellValue:
    item = table.columns[position]
    column_number = position + 1
    if item.treatment == "EMPTY" or symbol == EMPTY:
        return EMPTY_CELL
    formula = "=" if item.column.column_type == "FORMULA" else ""
    if item.treatment == "PLACEHOLDER":
        if item.column.column_type == "DECIMAL":
            return CellValue(f"{row}{table.decimal_separator}{'0' * (profile.scale - 1)}{position % 9 + 1}", "TEXT")
        if item.column.column_type == "DATE":
            return CellValue((date(9000, 1, 1) + timedelta(days=row)).isoformat(), "TEXT")
        if item.column.column_type == "BOOLEAN":
            return CellValue("false", "BOOLEAN")
        return CellValue(f"{formula}{label(table_number, column_number, row)}-p", "FORMULA" if formula else "TEXT")
    assert symbol is not None
    if item.treatment == "NUMBER":
        return CellValue(_number(item.bands[symbol], profile.scale, table.decimal_separator, chance), item.cell_kind)
    if item.treatment == "DATE":
        low, high = item.bands[symbol]
        month = chance.randrange(int(low), max(int(high), int(low) + 1))
        day = date(month // 12 + profile.date_shift_years, month % 12 + 1, chance.randint(1, 28))
        return CellValue(day.isoformat(), item.cell_kind)
    if item.treatment == "TOKEN":
        return CellValue(f"{formula}{label(table_number, column_number, row)}-x", item.cell_kind)
    text = item.literals.get(symbol) or formula + label(table_number, column_number, symbol)
    return CellValue(text, item.cell_kind)


def _number(band: tuple[Decimal, Decimal], scale: int, separator: str, chance: random.Random) -> str:
    low, high = (int(edge.scaleb(scale)) for edge in band)
    units = chance.randrange(low, high if high > low else low + 100)
    # A last digit no source number can have, because sources have two decimal places fewer.
    units = units - units % 10 + chance.randint(1, 9)
    return f"{Decimal(units).scaleb(-scale):.{scale}f}".replace(".", separator)


def totals_of(tables: tuple[DataTable, ...]) -> tuple[ColumnTotal, ...]:
    """Exact sums of the numeric columns that state at most one unit."""
    totals: list[ColumnTotal] = []
    for table in tables:
        for position, column in enumerate(table.columns):
            if column.column_type != "DECIMAL" or len(column.units) > 1:
                continue
            found = [decimal_of(record.values[position], table.decimal_separator) for record in table.records]
            numbers = [number for number in found if number is not None]
            unit = column.units[0] if column.units else None
            totals.append(ColumnTotal(table.name, column.name, unit, sum(numbers, Decimal(0)), len(numbers)))
    return tuple(totals)
