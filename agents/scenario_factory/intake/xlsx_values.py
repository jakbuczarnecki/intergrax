# © Artur Czarnecki. All rights reserved.

"""Numbers and dates of XLSX cells, without binary floating point."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Context, Decimal, InvalidOperation
from xml.etree.ElementTree import Element

from .dataset import CellValue
from .tabular import malformed

_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
#: A spreadsheet holds 15 significant digits; longer fractions are the binary form of a shorter number.
_SHOWN = Context(prec=15)
_BUILTIN_DATE_FORMATS = frozenset({14, 15, 16, 17, 22})
_MAX_MAGNITUDE = 30
_MAX_SERIAL = 2_958_465


def _is_date_format(code: str) -> bool:
    plain: list[str] = []
    closing: str | None = None
    for char in code:
        if closing is not None:
            closing = None if char == closing else closing
        elif char in ('"', "["):
            closing = '"' if char == '"' else "]"
        else:
            plain.append(char.lower())
    return any(char in plain for char in "yd")


def date_styles(styles: Element | None) -> frozenset[int]:
    """Cell style indexes that show a number as a date."""
    if styles is None:
        return frozenset()
    custom = {
        item.get("numFmtId"): item.get("formatCode", "") for item in styles.iterfind(f"{_MAIN}numFmts/{_MAIN}numFmt")
    }
    found: set[int] = set()
    for index, style in enumerate(styles.iterfind(f"{_MAIN}cellXfs/{_MAIN}xf")):
        number = style.get("numFmtId", "0")
        if number in custom:
            if _is_date_format(custom[number]):
                found.add(index)
        elif number.isdigit() and int(number) in _BUILTIN_DATE_FORMATS:
            found.add(index)
    return frozenset(found)


def number_value(raw: str, *, is_date: bool, date1904: bool, place: str) -> CellValue:
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise malformed("a number cell does not hold a number", place) from exc
    if not value.is_finite() or abs(value.adjusted()) > _MAX_MAGNITUDE or len(raw) > 64:
        raise malformed("a number is out of range", place)
    if value != value.to_integral_value() and len(value.as_tuple().digits) > _SHOWN.prec:
        value = _SHOWN.create_decimal(value).normalize()
    if is_date and value == value.to_integral_value() and 60 < value <= _MAX_SERIAL:
        epoch = date(1904, 1, 1) if date1904 else date(1899, 12, 30)
        return CellValue((epoch + timedelta(days=int(value))).isoformat(), "DATE")
    return CellValue(format(value, "f"), "NUMBER")
