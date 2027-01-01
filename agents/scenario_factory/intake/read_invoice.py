# © Artur Czarnecki. All rights reserved.

"""Structured invoice XML: UBL 2.x invoice and credit note, and the Polish KSeF ``Faktura`` (VAT).

The stated line total of the document must equal the sum of the imported lines; a currency is
required and every amount is in it.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from xml.etree.ElementTree import Element

from .dataset import EMPTY_CELL, CellValue, DataRecord, DataTable, SourcePointer, decimal_of
from .errors import ExportRefused, IntakeRefusalCode
from .read_xml import parse_xml
from .tabular import ExportLimits, build_table, limit_refusal, malformed

_UBL = "urn:oasis:names:specification:ubl:schema:xsd:"
_CAC = "{urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2}"
_CBC = "{urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2}"
_KSEF_NET = tuple(f"P_13_{part}" for part in ("1", "2", "3", "4", "5", "6_1", "6_2", "6_3", "7", "8", "9", "10", "11"))

Field = tuple[str, str, tuple[str, ...]]


def _unsupported(what: str, place: str) -> ExportRefused:
    return ExportRefused(
        IntakeRefusalCode.EXPORT_UNSUPPORTED,
        what=what,
        place=place,
        action="send a UBL 2.x invoice or credit note, or a KSeF VAT invoice",
    )


def _required(element: Element, path: str, place: str) -> str:
    text = (element.findtext(path) or "").strip()
    if not text:
        raise malformed(f"element {path.rsplit('}', 1)[-1]!r} is missing", place)
    return text


def _amount(text: str, place: str) -> Decimal:
    value = decimal_of(CellValue(text), ".")
    if value is None:
        raise malformed("an amount is not a plain decimal number", place)
    return value


def _currency(code: str, place: str) -> str:
    if len(code) != 3 or not code.isascii() or not code.isalpha() or not code.isupper():
        raise malformed("the currency is not a three-letter code", place)
    return code


def _money(element: Element, path: str, currency: str, place: str) -> str:
    text = _required(element, path, place)
    found = element.find(path)
    stated = None if found is None else found.get("currencyID")
    if stated != currency:
        raise malformed(f"an amount does not state the document currency {currency}", place)
    _amount(text, place)
    return text


def _total_check(lines: Sequence[str], stated: Decimal, place: str) -> None:
    total = sum((Decimal(item) for item in lines), Decimal(0))
    if total != stated:
        raise ExportRefused(
            IntakeRefusalCode.EXPORT_TOTALS,
            what=f"the lines add up to {total} and the document states {stated}",
            place=place,
            action="correct the invoice in the source system",
        )


def _table(name: str, rows: Sequence[tuple[SourcePointer, Sequence[Field]]]) -> DataTable:
    header = tuple((field, ()) for field, _, _ in rows[0][1])
    units: list[set[str]] = [set() for _ in header]
    records = []
    for pointer, fields in rows:
        for index, (_, _, stated) in enumerate(fields):
            units[index].update(stated)
        records.append(DataRecord(pointer, tuple(CellValue(text) if text else EMPTY_CELL for _, text, _ in fields)))
    stated_header = tuple((field, tuple(sorted(found))) for (field, _), found in zip(header, units, strict=True))
    return build_table(name, stated_header, records)


def _ubl(root: Element, kind: str, table: str, pointer: SourcePointer, limits: ExportLimits) -> tuple[DataTable, ...]:
    place = pointer.describe()
    line_name, quantity_name = (
        ("CreditNoteLine", "CreditedQuantity") if kind == "CreditNote" else ("InvoiceLine", "InvoicedQuantity")
    )
    number = _required(root, f"{_CBC}ID", place)
    issued = _required(root, f"{_CBC}IssueDate", place)
    currency = _currency(_required(root, f"{_CBC}DocumentCurrencyCode", place), place)
    total_path = f"{_CAC}LegalMonetaryTotal/{_CBC}"
    net = _money(root, f"{total_path}LineExtensionAmount", currency, place)
    payable = _money(root, f"{total_path}PayableAmount", currency, place)
    found = root.findall(f"{_CAC}{line_name}")
    if not found:
        raise malformed("the invoice has no lines", place)
    if len(found) > limits.max_rows:
        raise limit_refusal("too many lines", place)
    rows = []
    amounts: list[str] = []
    for position, line in enumerate(found, start=1):
        element = f"/{kind}/{line_name}[{position}]"
        where = SourcePointer(pointer.source_id, pointer.content_digest, element=element)
        at = where.describe()
        quantity = _required(line, f"{_CBC}{quantity_name}", at)
        _amount(quantity, at)
        measure = line.find(f"{_CBC}{quantity_name}")
        unit = None if measure is None else measure.get("unitCode")
        amount = _money(line, f"{_CBC}LineExtensionAmount", currency, at)
        price_path = f"{_CAC}Price/{_CBC}PriceAmount"
        price = "" if line.find(price_path) is None else _money(line, price_path, currency, at)
        amounts.append(amount)
        rows.append(
            (
                where,
                (
                    ("invoice_number", number, ()),
                    ("line_id", _required(line, f"{_CBC}ID", at), ()),
                    ("item", (line.findtext(f"{_CAC}Item/{_CBC}Name") or "").strip(), ()),
                    ("quantity", quantity, (unit,) if unit else ()),
                    ("unit_price", price, (currency,)),
                    ("net_amount", amount, (currency,)),
                    ("currency", currency, ()),
                ),
            )
        )
    _total_check(amounts, Decimal(net), place)
    head = (
        ("invoice_number", number, ()),
        ("issue_date", issued, ()),
        ("net_total", net, (currency,)),
        ("payable_total", payable, (currency,)),
        ("currency", currency, ()),
    )
    head_pointer = SourcePointer(pointer.source_id, pointer.content_digest, element=f"/{kind}")
    return (_table(f"{table}.invoice", [(head_pointer, head)]), _table(f"{table}.lines", rows))


def _ksef(
    root: Element, namespace: str, table: str, pointer: SourcePointer, limits: ExportLimits
) -> tuple[DataTable, ...]:
    place = pointer.describe()
    body = root.find(f"{namespace}Fa")
    if body is None:
        raise malformed("element 'Fa' is missing", place)
    if _required(body, f"{namespace}RodzajFaktury", place) != "VAT":
        raise _unsupported("only the ordinary VAT invoice is read, not a correction or an advance", place)
    currency = _currency(_required(body, f"{namespace}KodWaluty", place), place)
    number = _required(body, f"{namespace}P_2", place)
    issued = _required(body, f"{namespace}P_1", place)
    gross = _required(body, f"{namespace}P_15", place)
    _amount(gross, place)
    nets = [(body.findtext(f"{namespace}{name}") or "").strip() for name in _KSEF_NET]
    stated = [_amount(text, place) for text in nets if text]
    if not stated:
        raise malformed("the net totals P_13 are missing", place)
    found = body.findall(f"{namespace}FaWiersz")
    if not found:
        raise malformed("the invoice has no lines", place)
    if len(found) > limits.max_rows:
        raise limit_refusal("too many lines", place)
    rows = []
    amounts: list[str] = []
    for position, line in enumerate(found, start=1):
        where = SourcePointer(pointer.source_id, pointer.content_digest, element=f"/Faktura/Fa/FaWiersz[{position}]")
        at = where.describe()
        amount = _required(line, f"{namespace}P_11", at)
        _amount(amount, at)
        quantity = (line.findtext(f"{namespace}P_8B") or "").strip()
        price = (line.findtext(f"{namespace}P_9A") or "").strip()
        for text in (quantity, price):
            if text:
                _amount(text, at)
        unit = (line.findtext(f"{namespace}P_8A") or "").strip()
        amounts.append(amount)
        rows.append(
            (
                where,
                (
                    ("invoice_number", number, ()),
                    ("line_id", _required(line, f"{namespace}NrWierszaFa", at), ()),
                    ("item", (line.findtext(f"{namespace}P_7") or "").strip(), ()),
                    ("quantity", quantity, (unit,) if unit else ()),
                    ("unit_price", price, (currency,)),
                    ("net_amount", amount, (currency,)),
                    ("currency", currency, ()),
                ),
            )
        )
    _total_check(amounts, sum(stated, Decimal(0)), place)
    head = (
        ("invoice_number", number, ()),
        ("issue_date", issued, ()),
        ("net_total", str(sum(stated, Decimal(0))), (currency,)),
        ("payable_total", gross, (currency,)),
        ("currency", currency, ()),
    )
    head_pointer = SourcePointer(pointer.source_id, pointer.content_digest, element="/Faktura/Fa")
    return (_table(f"{table}.invoice", [(head_pointer, head)]), _table(f"{table}.lines", rows))


def read_invoice(
    content: bytes, *, table: str, source_id: str, digest: str, limits: ExportLimits
) -> tuple[DataTable, ...]:
    pointer = SourcePointer(source_id, digest)
    root = parse_xml(content, place=pointer.describe(), limits=limits)
    namespace, _, local = root.tag.rpartition("}")
    for kind in ("Invoice", "CreditNote"):
        if root.tag == "{" + f"{_UBL}{kind}-2" + "}" + kind:
            return _ubl(root, kind, table, pointer, limits)
    if local == "Faktura" and namespace:
        return _ksef(root, namespace + "}", table, pointer, limits)
    raise _unsupported(f"root element {local!r} is not a supported invoice", pointer.describe())
