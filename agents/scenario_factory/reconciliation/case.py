# © Artur Czarnecki. All rights reserved.

"""One case of the Reconciliation family: ``case.json`` and the CSV files of its kind (set format 1).

A value that is not there stays ``None`` (not known). A value that is there and cannot be read
refuses the case: a guess would turn into a loss or into a clean result.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

from intergrax.contracts.validation import compute_sha256_content_digest

from agents.scenario_factory.intake.dataset import DataRecord, DataTable, date_of, decimal_of
from agents.scenario_factory.intake.errors import ExportRefused
from agents.scenario_factory.intake.read_csv import read_csv
from agents.scenario_factory.intake.tabular import ExportLimits

from .errors import refused

CaseKind = Literal["INVOICE_TO_ORDER", "TIME_TO_CONTRACT"]

MAX_FILE_BYTES: Final = 20_000_000
MAX_NUMBER_CHARS: Final = 30
_CURRENCY: Final = re.compile(r"[A-Z]{3}")


@dataclass(frozen=True, slots=True)
class FileShape:
    columns: tuple[str, ...]
    #: Columns that together name one record; the first is the id.
    key: tuple[str, ...]
    numbers: tuple[str, ...] = ()
    dates: tuple[str, ...] = ()


_BILLED_ORDER: Final = FileShape(
    columns=(
        "invoice_id",
        "line_no",
        "supplier_id",
        "order_id",
        "order_line_no",
        "item_id",
        "quantity",
        "unit_price",
        "currency",
        "invoiced_on",
        "document_type",
        "corrects_invoice_id",
    ),  # fmt: skip
    key=("invoice_id", "line_no"),
    numbers=("quantity", "unit_price"),
    dates=("invoiced_on",),
)

CASE_FILES: Final[Mapping[CaseKind, Mapping[str, FileShape]]] = MappingProxyType(
    {
        "INVOICE_TO_ORDER": MappingProxyType(
            {
                "orders.csv": FileShape(
                    columns=(
                        "order_id",
                        "line_no",
                        "supplier_id",
                        "item_id",
                        "quantity",
                        "unit_price",
                        "currency",
                        "ordered_on",
                    ),  # fmt: skip
                    key=("order_id", "line_no"),
                    numbers=("quantity", "unit_price"),
                    dates=("ordered_on",),
                ),
                "receipts.csv": FileShape(
                    columns=("receipt_id", "order_id", "line_no", "quantity", "received_on"),
                    key=("receipt_id", "line_no"),
                    numbers=("quantity",),
                    dates=("received_on",),
                ),
                "invoices.csv": _BILLED_ORDER,
            }
        ),
        "TIME_TO_CONTRACT": MappingProxyType(
            {
                "time_entries.csv": FileShape(
                    columns=("entry_id", "project_id", "person_id", "role", "worked_on", "hours", "billable"),
                    key=("entry_id",),
                    numbers=("hours",),
                    dates=("worked_on",),
                ),
                "contracts.csv": FileShape(
                    columns=(
                        "contract_id",
                        "project_id",
                        "role",
                        "hourly_rate",
                        "currency",
                        "valid_from",
                        "valid_to",
                        "monthly_hours_cap",
                    ),  # fmt: skip
                    key=("contract_id", "role", "valid_from"),
                    numbers=("hourly_rate", "monthly_hours_cap"),
                    dates=("valid_from", "valid_to"),
                ),
                "invoice_lines.csv": FileShape(
                    columns=(
                        "invoice_id",
                        "line_no",
                        "project_id",
                        "role",
                        "period_from",
                        "period_to",
                        "hours",
                        "hourly_rate",
                        "currency",
                        "document_type",
                        "corrects_invoice_id",
                    ),  # fmt: skip
                    key=("invoice_id", "line_no"),
                    numbers=("hours", "hourly_rate"),
                    dates=("period_from", "period_to"),
                ),
            }
        ),
    }
)


@dataclass(frozen=True, slots=True, order=True)
class Ref:
    """One record of the case. ``line`` is empty where the file has no line number."""

    file: str
    key: str

    def text(self) -> str:
        return f"{self.file}:{self.key}"


@dataclass(frozen=True, slots=True)
class Row:
    ref: Ref
    texts: Mapping[str, str]
    numbers: Mapping[str, Decimal | None]
    dates: Mapping[str, date | None]
    table: DataTable
    record: DataRecord
    #: The value of the key columns, as a finding addresses the record.
    record_key: str

    def text(self, column: str) -> str | None:
        return self.texts[column] or None


@dataclass(frozen=True, slots=True)
class Case:
    kind: CaseKind
    period_from: date
    period_to: date
    price_tolerance_percent: Decimal
    quantity_tolerance: Decimal
    currency: str
    rows: Mapping[str, tuple[Row, ...]]
    #: Digest of the bytes of every file of the case.
    digests: Mapping[str, str]


def read_bytes(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise refused("file_missing", f"{path.parent.name}/{path.name}: the file is not there; add it")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise refused("file_too_large", f"{path.parent.name}/{path.name}: over {MAX_FILE_BYTES} bytes; split it")
    return path.read_bytes()


def read_json(path: Path) -> dict[str, object]:
    content = read_bytes(path)
    try:
        loaded: object = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise refused("bad_json", f"{path.parent.name}/{path.name}: not a UTF-8 JSON file; correct it") from exc
    if not isinstance(loaded, dict):
        raise refused("bad_json", f"{path.parent.name}/{path.name}: a JSON object is expected")
    return {str(key): value for key, value in loaded.items()}


def plain_number(text: str, place: str) -> Decimal:
    """A plain, not negative decimal written as text."""
    found = None
    if len(text) <= MAX_NUMBER_CHARS and re.fullmatch(r"[0-9]+(\.[0-9]+)?", text):
        found = Decimal(text)
    if found is None:
        raise refused("bad_value", f"{place}: not a plain number of zero or more with a decimal point; correct it")
    return found


def _day(value: object, place: str) -> date:
    try:
        return date.fromisoformat(value if isinstance(value, str) else "")
    except ValueError as exc:
        raise refused("bad_value", f"{place}: an ISO date YYYY-MM-DD is expected") from exc


def load_case(directory: Path) -> Case:
    stated = read_json(directory / "case.json")
    place = f"{directory.name}/case.json"
    stated_kind = stated.get("kind")
    kind: CaseKind | None = next((known for known in CASE_FILES if known == stated_kind), None)
    if kind is None:
        raise refused("bad_kind", f"{place}: kind is INVOICE_TO_ORDER or TIME_TO_CONTRACT")
    period = stated.get("period")
    if not isinstance(period, dict):
        raise refused("bad_value", f"{place}: period holds from and to")
    first, last = _day(period.get("from"), place), _day(period.get("to"), place)
    if last < first:
        raise refused("bad_value", f"{place}: the period ends before it starts")
    currency = stated.get("currency")
    if not isinstance(currency, str) or _CURRENCY.fullmatch(currency) is None:
        raise refused("bad_value", f"{place}: currency is a three letter code")
    tolerances: list[Decimal] = []
    for name in ("price_tolerance_percent", "quantity_tolerance"):
        value = stated.get(name)
        if not isinstance(value, str):
            raise refused("bad_value", f"{place}: {name} is a decimal written as text")
        tolerances.append(plain_number(value, f"{place}, {name}"))
    rows: dict[str, tuple[Row, ...]] = {}
    digests: dict[str, str] = {"case.json": compute_sha256_content_digest(read_bytes(directory / "case.json"))}
    for name, shape in CASE_FILES[kind].items():
        content = read_bytes(directory / name)
        digests[name] = compute_sha256_content_digest(content)
        rows[name] = _rows(content, name, shape, digests[name])
    return Case(kind, first, last, tolerances[0], tolerances[1], currency, rows, digests)


def _rows(content: bytes, name: str, shape: FileShape, digest: str) -> tuple[Row, ...]:
    try:
        table = read_csv(content, table=name, source_id=name, digest=digest, limits=ExportLimits(), delimiter=",")
    except ExportRefused as exc:
        raise refused("bad_file", f"{name}: {exc}") from exc
    positions: dict[str, int] = {}
    for column in shape.columns:
        index = table.column_index(column)
        if index is None:
            raise refused("column_missing", f"{name}: there is no column {column!r}; add it")
        positions[column] = index
    return tuple(_row(table, record, name, shape, positions) for record in table.records)


def _row(table: DataTable, record: DataRecord, name: str, shape: FileShape, positions: dict[str, int]) -> Row:
    texts: dict[str, str] = {}
    numbers: dict[str, Decimal | None] = {}
    dates: dict[str, date | None] = {}
    for column, index in positions.items():
        value = record.values[index]
        text = value.text.strip()
        place = f"{record.pointer.describe()}, column {column!r}"
        texts[column] = text
        if column in shape.numbers:
            numbers[column] = None if not text else plain_number(text, place)
            if text and decimal_of(value, ".") is None:
                raise refused("bad_value", f"{place}: a formula is not a number")
        if column in shape.dates:
            dates[column] = None if not text else date_of(value)
            if text and dates[column] is None:
                raise refused("bad_value", f"{place}: an ISO date YYYY-MM-DD is expected")
    if not texts[shape.key[0]]:
        raise refused("no_id", f"{record.pointer.describe()}: the record has no {shape.key[0]}; name it")
    # The label format names a record by id and, where the file bills lines, by line number.
    named = shape.key[:2] if "line_no" in shape.key else shape.key[:1]
    ref = Ref(name, ":".join(texts[column] for column in named))
    return Row(ref, texts, numbers, dates, table, record, ":".join(texts[column] for column in shape.key))
