# © Artur Czarnecki. All rights reserved.

"""CSV exports. Every value stays text; a formula cell is marked and never evaluated."""

from __future__ import annotations

import csv
import io

from .dataset import EMPTY_CELL, CellValue, DataRecord, DataTable, DecimalSeparator, SourcePointer, decimal_of
from .tabular import ExportLimits, build_table, header_names, limit_refusal, malformed

_DELIMITERS = (",", ";", "\t", "|")


def _cell(text: str, separator: DecimalSeparator) -> CellValue:
    if not text.strip():
        return EMPTY_CELL
    if text[0] in "=@" or (text[0] in "+-\t\r" and decimal_of(CellValue(text.lstrip("+")), separator) is None):
        return CellValue(text, "FORMULA")
    return CellValue(text)


def _delimiter(text: str, declared: str | None, place: str) -> str:
    if declared is not None:
        if declared not in _DELIMITERS:
            raise malformed("delimiter is not supported", place, "use comma, semicolon, tab or pipe")
        return declared
    first = text.split("\n", 1)[0]
    counts = sorted(((first.count(item), item) for item in _DELIMITERS), reverse=True)
    if counts[0][0] and counts[0][0] == counts[1][0]:
        raise malformed("delimiter is ambiguous", place, "declare the delimiter of the export")
    return counts[0][1] if counts[0][0] else ","


def read_csv(
    content: bytes,
    *,
    table: str,
    source_id: str,
    digest: str,
    limits: ExportLimits,
    separator: DecimalSeparator = ".",
    delimiter: str | None = None,
) -> DataTable:
    where = f"source {source_id!r}"
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise malformed("the file is not UTF-8 text", where, "export as UTF-8") from exc
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=_delimiter(text, delimiter, where), strict=True)
    header: tuple[tuple[str, tuple[str, ...]], ...] = ()
    records: list[DataRecord] = []
    line = 1
    try:
        for cells in reader:
            start, line = line, reader.line_num + 1
            place = f"{where}, row {start}"
            if not any(cell.strip() for cell in cells):
                continue
            if not header:
                header = header_names(cells, place, limits)
                continue
            if len(cells) != len(header):
                raise malformed(f"row has {len(cells)} cells and the header has {len(header)}", place)
            if any(len(cell) > limits.max_cell_chars for cell in cells):
                raise limit_refusal("a cell is too long", place)
            if len(records) >= limits.max_rows:
                raise limit_refusal("too many rows", place)
            pointer = SourcePointer(source_id, digest, row=start)
            records.append(DataRecord(pointer, tuple(_cell(cell, separator) for cell in cells)))
    except csv.Error as exc:
        raise malformed("the CSV structure is broken", f"{where}, row {line}") from exc
    if not header:
        raise malformed("the file holds no header row", where)
    return build_table(table, header, records, separator)
