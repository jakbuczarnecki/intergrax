# © Artur Czarnecki. All rights reserved.

"""File intake of customer exports (SFP-S7-03) over the one upload path of :mod:`.service`.

Declaration, secret and malware screening and release happen there; only a released source is
read. An import is all or nothing: one refused source or one wrong total refuses it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from intergrax.integrations.contracts.document_parser import DocumentParser

from .classification import FieldClassificationRecord, FieldDeclaration, classify
from .dataset import ColumnTotal, DataSet, DataTable, DecimalSeparator, decimal_of
from .errors import ExportRefused, IntakeRefusalCode
from .manifest import SourceIntakeManifest
from .read_csv import read_csv
from .read_invoice import read_invoice
from .read_pdf import read_pdf
from .read_xlsx import read_xlsx
from .service import IntakeScope, SourceIntakeService, SourceUpload
from .tabular import ExportLimits, limit_refusal

ExportFormat = Literal["CSV", "XLSX", "PDF", "INVOICE_XML"]


@dataclass(frozen=True, slots=True)
class ExportSource:
    """One file; ``label`` names its tables and is the same for the same kind of export."""

    label: str
    format: ExportFormat
    upload: SourceUpload
    decimal_separator: DecimalSeparator = "."
    delimiter: str | None = None


@dataclass(frozen=True, slots=True)
class ControlTotal:
    """A sum the source system itself reports; the import must equal it."""

    table: str
    column: str
    total: Decimal
    unit: str


@dataclass(frozen=True, slots=True)
class ExportControls:
    rows: Mapping[str, int] = field(default_factory=dict)
    totals: Sequence[ControlTotal] = ()
    #: Column that states the currency of each row, by table name.
    currency_columns: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExportImport:
    data: DataSet
    manifest: SourceIntakeManifest
    #: Which columns are personal (SFP-S7-04); what it does not clear is masked.
    classification: FieldClassificationRecord


def _totals_refusal(what: str, place: str) -> ExportRefused:
    return ExportRefused(
        IntakeRefusalCode.EXPORT_TOTALS,
        what=what,
        place=place,
        action="check that the file is complete and holds no summary rows",
    )


def _read(
    source: ExportSource, digest: str, limits: ExportLimits, pdf_parser: DocumentParser | None
) -> tuple[DataTable, ...]:
    content, source_id = source.upload.content, source.upload.source_id
    if source.format == "CSV":
        table = read_csv(
            content,
            table=source.label,
            source_id=source_id,
            digest=digest,
            limits=limits,
            separator=source.decimal_separator,
            delimiter=source.delimiter,
        )
        return (table,)
    if source.format == "PDF":
        table = read_pdf(
            content, table=source.label, source_id=source_id, digest=digest, limits=limits, parser=pdf_parser
        )
        return (table,)
    reader = read_xlsx if source.format == "XLSX" else read_invoice
    return reader(content, table=source.label, source_id=source_id, digest=digest, limits=limits)


def _merge(tables: dict[str, DataTable], table: DataTable, limits: ExportLimits) -> None:
    """Rows of several files of one kind form one table; different columns refuse the import."""
    known = tables.get(table.name)
    if known is None:
        tables[table.name] = table
        return
    shape = [column.name for column in table.columns]
    if shape != [column.name for column in known.columns] or known.decimal_separator != table.decimal_separator:
        raise ExportRefused(
            IntakeRefusalCode.EXPORT_MALFORMED,
            what="files of one label have different columns",
            place=f"table {table.name!r}",
            action="give different exports different labels",
        )
    records = known.records + table.records
    if len(records) > limits.max_rows:
        raise limit_refusal("too many rows", f"table {table.name!r}")
    columns = []
    for old, new in zip(known.columns, table.columns, strict=True):
        if old.column_type != new.column_type and "EMPTY" not in (old.column_type, new.column_type):
            column_type = "FORMULA" if "FORMULA" in (old.column_type, new.column_type) else "TEXT"
        else:
            column_type = new.column_type if old.column_type == "EMPTY" else old.column_type
        columns.append(type(old)(old.name, column_type, tuple(sorted({*old.units, *new.units}))))
    tables[table.name] = DataTable(table.name, tuple(columns), records, table.decimal_separator)


def _column_totals(table: DataTable, currency_column: str | None) -> list[ColumnTotal]:
    currency_index = None
    if currency_column is not None:
        currency_index = table.column_index(currency_column)
        if currency_index is None:
            raise _totals_refusal(f"currency column {currency_column!r} is missing", f"table {table.name!r}")
    found: list[ColumnTotal] = []
    for index, column in enumerate(table.columns):
        if column.column_type != "DECIMAL":
            continue
        sums: dict[str | None, tuple[Decimal, int]] = {}
        for record in table.records:
            number = decimal_of(record.values[index], table.decimal_separator)
            if number is None:
                continue
            unit = column.units[0] if len(column.units) == 1 else None
            if unit is None and currency_index is not None:
                unit = record.values[currency_index].text.strip()
                if not unit:
                    raise _totals_refusal("a value has no stated currency", record.pointer.describe())
            total, count = sums.get(unit, (Decimal(0), 0))
            sums[unit] = (total + number, count + 1)
        found += [ColumnTotal(table.name, column.name, unit, total, count) for unit, (total, count) in sums.items()]
    return found


def _check_controls(data: Mapping[str, DataTable], totals: Sequence[ColumnTotal], controls: ExportControls) -> None:
    for name, rows in controls.rows.items():
        table = data.get(name)
        if table is None or len(table.records) != rows:
            found = "no table" if table is None else f"{len(table.records)} rows"
            raise _totals_refusal(f"the source reports {rows} rows and the import has {found}", f"table {name!r}")
    for control in controls.totals:
        place = f"table {control.table!r}, column {control.column!r}"
        found_totals = [
            item
            for item in totals
            if (item.table, item.column) == (control.table, control.column) and item.unit in (control.unit, None)
        ]
        if not control.unit or len(found_totals) != 1:
            raise _totals_refusal(f"no total in {control.unit!r} can be computed", place)
        if found_totals[0].total != control.total:
            raise _totals_refusal(
                f"the source reports {control.total} and the import adds up to {found_totals[0].total}", place
            )


def import_exports(
    intake: SourceIntakeService,
    *,
    authorized: IntakeScope,
    requested: IntakeScope,
    sources: Sequence[ExportSource],
    controls: ExportControls | None = None,
    limits: ExportLimits | None = None,
    pdf_parser: DocumentParser | None = None,
    declared: Sequence[FieldDeclaration] = (),
) -> ExportImport:
    """Screen every file through ``intake`` and read the released ones into one data set.

    ``pdf_parser`` is a document parser of the platform; without one a PDF is refused.
    """
    limits = limits or ExportLimits()
    controls = controls or ExportControls()
    outcome = intake.intake(authorized=authorized, requested=requested, uploads=[source.upload for source in sources])
    for source, record in zip(sources, outcome.manifest.sources, strict=True):
        if record.validation_status != "SCAN_PASS":
            reasons = ", ".join(reason.value for reason in outcome.findings[record.source_id])
            raise ExportRefused(
                IntakeRefusalCode.EXPORT_SCREENING,
                what=f"screening refused the file ({reasons})",
                place=f"source {record.source_id!r}",
                action="send a clean file; an XLSX file is uploaded with source kind OTHER",
            )
    tables: dict[str, DataTable] = {}
    for source, record in zip(sources, outcome.manifest.sources, strict=True):
        for table in _read(source, record.content_digest, limits, pdf_parser):
            _merge(tables, table, limits)
    totals = [
        total for name, table in tables.items() for total in _column_totals(table, controls.currency_columns.get(name))
    ]
    _check_controls(tables, totals, controls)
    data = DataSet.sealed(
        tenant_id=requested.tenant_id,
        workspace_id=requested.workspace_id,
        mission_id=requested.mission_id,
        tables=tuple(tables.values()),
        totals=tuple(totals),
    )
    return ExportImport(data, outcome.manifest, classify(data, declared))
