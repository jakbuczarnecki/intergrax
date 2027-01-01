# © Artur Czarnecki. All rights reserved.

"""SFP-S7-07 disclosure check: source, classification and replica in, violations out.

The check does not use the generator or its profile. It derives the classes of the source itself
from the published rules (``replica_contracts``), reads the replica cell by cell and refuses what it
cannot place. A violation names the place and never quotes a source value.
"""

from __future__ import annotations

import hashlib
import math
import re
from bisect import bisect_right
from collections import Counter
from datetime import date
from decimal import Decimal
from itertools import combinations

from .classification import FieldClassificationRecord
from .dataset import CellValue, DataSet, DataTable, date_of, decimal_of
from .replica_contracts import (
    COMBINATION_SIZE,
    MAX_BANDS,
    RARE_BELOW,
    TOLERANCE_BP,
)

#: The only text a replica may hold; one flat repetition, so matching is linear.
_SYNTHETIC = re.compile(r"=?syn-t[0-9]+-c[0-9]+-[0-9]+(-[px])?")
_Forms = set[str | Decimal | date]


def check_replica(source: DataSet, classification: FieldClassificationRecord, replica: DataSet) -> tuple[str, ...]:
    """Empty means: same schema, no source value, no rare combination, shares within tolerance."""
    if _schema(source) != _schema(replica):
        return ("the replica does not have the tables, columns, types and row counts of the source",)
    known = _source_forms(source)
    found: list[str] = []
    years = [day.year for table in source.tables for day in _dates(table)]
    shift = 28 * ((max(years) - min(years)) // 28 + 1) if years else 0
    for original, made in zip(source.tables, replica.tables, strict=True):
        found.extend(_values(original, made, known))
        found.extend(_distributions(original, made, classification, shift))
    return tuple(found)


def _schema(data: DataSet) -> tuple[object, ...]:
    return tuple((table.name, table.columns, table.decimal_separator, len(table.records)) for table in data.tables)


def _dates(table: DataTable) -> list[date]:
    return [day for record in table.records for value in record.values if (day := date_of(value)) is not None]


def _forms(value: CellValue, table: DataTable) -> _Forms:
    forms: _Forms = {value.text.strip().casefold()}
    number, day = decimal_of(value, table.decimal_separator), date_of(value)
    if number is not None:
        forms.add(number)
    if day is not None:
        forms.add(day)
    return forms


def _source_forms(source: DataSet) -> _Forms:
    known: _Forms = set()
    for table in source.tables:
        for record in table.records:
            for value in record.values:
                if value.text:
                    known |= _forms(value, table)
    return known


def _values(original: DataTable, made: DataTable, known: _Forms) -> list[str]:
    found: list[str] = []
    for position, column in enumerate(made.columns):
        # A boolean has two spellings; it cannot identify on its own and is judged in combinations.
        if column.column_type == "BOOLEAN":
            continue
        for row, record in enumerate(made.records, start=1):
            value = record.values[position]
            if not value.text:
                continue
            place = f"table {made.name!r}, column {column.name!r}, row {row}"
            if _forms(value, original) & known:
                found.append(f"{place}: a source value")
            elif decimal_of(value, made.decimal_separator) is None and date_of(value) is None:
                if _SYNTHETIC.fullmatch(value.text) is None:
                    found.append(f"{place}: text that is not a synthetic label")
    return found


def _ordinal_keys(table: DataTable, position: int, shift: int) -> list[Decimal | None] | None:
    column_type = table.columns[position].column_type
    keys: list[Decimal | None] = []
    for record in table.records:
        value = record.values[position]
        number = decimal_of(value, table.decimal_separator) if column_type == "DECIMAL" else None
        day = date_of(value) if column_type == "DATE" else None
        if not value.text:
            keys.append(None)
        elif number is not None:
            keys.append(number)
        elif day is not None:
            keys.append(Decimal((day.year - shift) * 12 + day.month - 1))
        else:
            return None
    return keys


def _band_starts(keys: list[Decimal]) -> list[Decimal]:
    target = max(RARE_BELOW, math.ceil(len(keys) / MAX_BANDS))
    starts, size = [min(keys)], 0
    for key, count in sorted(Counter(keys).items()):
        if size >= target:
            starts.append(key)
            size = 0
        size += count
    if size * 2 < target and len(starts) > 1:
        starts.pop()
    return starts


def _classes(original: DataTable, made: DataTable, position: int, shift: int) -> tuple[list[str], list[str]] | None:
    """Class of every source row and of every replica row of one column; ``None``: nothing is kept."""
    column = original.columns[position]
    texts = [record.values[position].text for record in original.records]
    mine = [record.values[position].text for record in made.records]
    if not any(texts):
        return ["" for _ in texts], ["" if not text else "?" for text in mine]
    keys = _ordinal_keys(original, position, 0) if column.column_type in ("DECIMAL", "DATE") else None
    if keys is not None:
        filled = [key for key in keys if key is not None]
        if min(filled) == max(filled):
            return None
        starts = _band_starts(filled)
        made_keys = _ordinal_keys(made, position, shift)
        if made_keys is None:
            return [""], ["?"]
        return (
            ["" if key is None else str(bisect_right(starts, key)) for key in keys],
            ["" if key is None else str(max(bisect_right(starts, key), 1)) for key in made_keys],
        )
    counts = Counter(text for text in texts if text)
    frequent = sorted(
        (text for text, count in counts.items() if count >= RARE_BELOW),
        key=lambda text: (-counts[text], hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()),
    )
    boolean = column.column_type == "BOOLEAN"
    if not boolean and sum(counts[text] for text in frequent) * 2 < sum(counts.values()):
        return ["x" if text else "" for text in texts], ["x" if text else "" for text in mine]
    rank = {text: str(number) for number, text in enumerate(frequent, start=1)}
    source_classes = ["" if not text else rank.get(text, "0") for text in texts]
    if boolean:
        return source_classes, ["" if not text else rank.get(text, "?") for text in mine]
    return source_classes, ["" if not text else text.rsplit("-", 1)[-1] for text in mine]


def _distributions(
    original: DataTable, made: DataTable, classification: FieldClassificationRecord, shift: int
) -> list[str]:
    found: list[str] = []
    before: dict[str, list[str]] = {}
    after: dict[str, list[str]] = {}
    for position, column in enumerate(original.columns):
        if classification.is_personal(original.name, column.name):
            continue
        classes = _classes(original, made, position, shift)
        if classes is not None:
            before[column.name], after[column.name] = classes
    rows = len(original.records)
    for name, classes_of_source in before.items():
        counts, mine = Counter(classes_of_source), Counter(after[name])
        for symbol, count in counts.items():
            if count >= RARE_BELOW and abs(mine[symbol] - count) * 10_000 > TOLERANCE_BP * rows:
                found.append(f"table {made.name!r}, column {name!r}: a class share is outside the tolerance")
        if any(symbol not in counts for symbol in mine):
            found.append(f"table {made.name!r}, column {name!r}: a class the source does not have")
    for size in range(1, COMBINATION_SIZE + 1):
        for names in combinations(before, size):
            counts = Counter(zip(*(before[name] for name in names), strict=True))
            for combination in set(zip(*(after[name] for name in names), strict=True)):
                if 0 < counts[combination] < RARE_BELOW:
                    found.append(f"table {made.name!r}, columns {', '.join(names)}: a rare combination of the source")
    return found
