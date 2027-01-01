# © Artur Czarnecki. All rights reserved.

"""XLSX exports, read from the package parts so that numbers keep their decimal text.

A spreadsheet library returns binary floating point numbers; money must not pass through one.
Formulas stay text: a cached result is not used, and nothing is evaluated.
"""

from __future__ import annotations

import io
import posixpath
import zipfile
import zlib
from xml.etree.ElementTree import Element

from .dataset import EMPTY_CELL, CellValue, DataRecord, DataTable, SourcePointer
from .read_xml import parse_xml
from .tabular import ExportLimits, build_table, header_names, limit_refusal, malformed
from .xlsx_values import date_styles, number_value

_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_RELATION_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_WORKBOOK = "xl/workbook.xml"


class _Workbook:
    def __init__(self, archive: zipfile.ZipFile, place: str, limits: ExportLimits) -> None:
        self._archive = archive
        self.place = place
        self.limits = limits

    def part(self, name: str) -> Element:
        try:
            content = self._archive.read(name)
        except KeyError as exc:
            raise malformed(f"part {name!r} is missing", self.place) from exc
        return parse_xml(content, place=f"{self.place}, part {name}", limits=self.limits)

    def optional(self, name: str) -> Element | None:
        return self.part(name) if name in self._archive.namelist() else None


def _text(element: Element) -> str:
    """Plain and rich text of a string item; phonetic hints are not part of the value."""
    parts = [element.findtext(f"{_MAIN}t") or ""]
    parts += [run.findtext(f"{_MAIN}t") or "" for run in element.findall(f"{_MAIN}r")]
    return "".join(parts)


def _column_of(reference: str, place: str) -> int:
    letters = reference.rstrip("0123456789")
    if not letters or len(letters) > 3 or not all("A" <= char <= "Z" for char in letters):
        raise malformed("a cell reference is not valid", place)
    index = 0
    for char in letters:
        index = index * 26 + ord(char) - ord("A") + 1
    return index - 1


def _value(cell: Element, shared: list[str], dates: frozenset[int], date1904: bool, place: str) -> CellValue:
    formula = cell.find(f"{_MAIN}f")
    if formula is not None:
        return CellValue("=" + (formula.text or ""), "FORMULA")
    kind = cell.get("t", "n")
    if kind == "inlineStr":
        inline = cell.find(f"{_MAIN}is")
        text = _text(inline) if inline is not None else ""
        return CellValue(text) if text else EMPTY_CELL
    raw = cell.findtext(f"{_MAIN}v")
    if raw is None or raw == "":
        return EMPTY_CELL
    if kind == "e":
        raise malformed("a cell holds a spreadsheet error value", place, "correct the cell in the source")
    if kind == "s":
        if not raw.isascii() or not raw.isdigit() or int(raw) >= len(shared):
            raise malformed("a shared string reference is not valid", place)
        return CellValue(shared[int(raw)]) if shared[int(raw)] else EMPTY_CELL
    if kind == "b":
        return CellValue("true" if raw == "1" else "false", "BOOLEAN")
    if kind in ("str", "d"):
        return CellValue(raw, "DATE" if kind == "d" else "TEXT")
    style = cell.get("s", "0")
    return number_value(raw, is_date=style.isdigit() and int(style) in dates, date1904=date1904, place=place)


def _sheet(
    book: _Workbook,
    root: Element,
    sheet: str,
    source_id: str,
    digest: str,
    shared: list[str],
    dates: frozenset[int],
    date1904: bool,
) -> tuple[tuple[tuple[str, tuple[str, ...]], ...], list[DataRecord]]:
    header: tuple[tuple[str, tuple[str, ...]], ...] = ()
    positions: list[int] = []
    records: list[DataRecord] = []
    previous = 0
    for row in root.iterfind(f"{_MAIN}sheetData/{_MAIN}row"):
        number_text = row.get("r", str(previous + 1))
        place = f"{book.place}, sheet {sheet!r}, row {number_text}"
        if not number_text.isdigit() or int(number_text) <= previous:
            raise malformed("row numbers are not ascending", place)
        number = previous = int(number_text)
        cells: dict[int, CellValue] = {}
        for order, cell in enumerate(row.findall(f"{_MAIN}c")):
            reference = cell.get("r")
            column = _column_of(reference, place) if reference else order
            if column >= book.limits.max_columns:
                raise limit_refusal("too many columns", place)
            if column in cells:
                raise malformed("a cell occurs twice", place)
            value = _value(cell, shared, dates, date1904, place)
            if len(value.text) > book.limits.max_cell_chars:
                raise limit_refusal("a cell is too long", place)
            if value.kind != "EMPTY":
                cells[column] = value
        if not cells:
            continue
        if not header:
            positions = sorted(cells)
            header = header_names([cells[position].text for position in positions], place, book.limits)
            continue
        if not set(cells) <= set(positions):
            raise malformed("a value stands in a column without a header", place, "give every column a header")
        if len(records) >= book.limits.max_rows:
            raise limit_refusal("too many rows", place)
        pointer = SourcePointer(source_id, digest, sheet=sheet, row=number)
        records.append(DataRecord(pointer, tuple(cells.get(position, EMPTY_CELL) for position in positions)))
    return header, records


def _read(book: _Workbook, table: str, source_id: str, digest: str) -> tuple[DataTable, ...]:
    workbook = book.part(_WORKBOOK)
    targets = {item.get("Id"): item.get("Target", "") for item in book.part("xl/_rels/workbook.xml.rels")}
    sheets = workbook.findall(f"{_MAIN}sheets/{_MAIN}sheet")
    if len(sheets) > book.limits.max_sheets:
        raise limit_refusal("too many sheets", book.place)
    strings = book.optional("xl/sharedStrings.xml")
    shared = [] if strings is None else [_text(item) for item in strings.findall(f"{_MAIN}si")]
    dates = date_styles(book.optional("xl/styles.xml"))
    properties = workbook.find(f"{_MAIN}workbookPr")
    date1904 = properties is not None and properties.get("date1904") in ("1", "true")
    tables: list[DataTable] = []
    for sheet in sheets:
        name = sheet.get("name", "")
        target = targets.get(sheet.get(_RELATION_ID))
        if not name or not target:
            raise malformed("a sheet has no name or no content", book.place)
        part = target.lstrip("/") if target.startswith("/") else posixpath.normpath(f"xl/{target}")
        header, records = _sheet(book, book.part(part), name, source_id, digest, shared, dates, date1904)
        if header:
            tables.append(build_table(f"{table}.{name}", header, records))
    if not tables:
        raise malformed("the workbook holds no data", book.place)
    return tuple(tables)


def read_xlsx(
    content: bytes, *, table: str, source_id: str, digest: str, limits: ExportLimits
) -> tuple[DataTable, ...]:
    """One table per sheet with data. Sizes of the package are limited by the screening."""
    place = f"source {source_id!r}"
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            return _read(_Workbook(archive, place, limits), table, source_id, digest)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as exc:
        raise malformed("the XLSX package cannot be opened", place) from exc
