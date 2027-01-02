# © Artur Czarnecki. All rights reserved.

"""The factory's own check of a finding against the data of its diagnostic run (SFP-S8-02).

The run's data is what the sandbox runner handed to its cases: the released sources, named with the
digest of their bytes. The factory reads them again itself. Arithmetic is exact decimal arithmetic;
currencies are never added together and never converted.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from decimal import Context, Decimal, Inexact, localcontext
from typing import Final

from intergrax.contracts.validation import compute_sha256_content_digest

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.execution.models import SandboxRunResult
from agents.scenario_factory.intake.classification import FieldDeclaration, classify, detect_field
from agents.scenario_factory.intake.dataset import DataRecord, DataSet, DataTable, decimal_of
from agents.scenario_factory.intake.masking import Masker, active_masker
from agents.scenario_factory.intake.read_csv import read_csv
from agents.scenario_factory.intake.read_invoice import read_invoice
from agents.scenario_factory.intake.read_xlsx import read_xlsx
from agents.scenario_factory.intake.tabular import ExportLimits
from agents.scenario_factory.testplan import CaseInputSource

from .errors import DiscoveryError
from .findings import LossLine, LossTerm, RecordRef, SourceLayout

_MAX_PLACES: Final = 20
#: Enough digits for three factors of fifty digits; a result that still needs rounding is refused.
_EXACT: Final = Context(prec=200, traps=[Inexact])


def refused(code: str, message: str) -> DiscoveryError:
    return DiscoveryError(f"sfx.finding.{code}", message)


def record_digest(table: DataTable, record: DataRecord) -> str:
    """Digest of the content of one record: every column with its value as the source writes it."""
    return canonical_digest(
        [[column.name, value.kind, value.text] for column, value in zip(table.columns, record.values, strict=True)]
    )


@dataclass(frozen=True, slots=True)
class FoundRecord:
    table: DataTable
    record: DataRecord
    layout: SourceLayout
    digest: str

    def text(self, column: str, place: str) -> str:
        index = self.table.column_index(column)
        if index is None:
            raise refused("column_missing", f"{place}: there is no column {column!r}; name an existing column")
        return self.record.values[index].text.strip()

    def number(self, column: str, place: str) -> Decimal:
        index = self.table.column_index(column)
        if index is None:
            raise refused("column_missing", f"{place}: there is no column {column!r}; name an existing column")
        found = decimal_of(self.record.values[index], self.table.decimal_separator)
        if found is None:
            raise refused("not_a_number", f"{place}: column {column!r} holds no plain number; check the record")
        return found

    def identity(self, place: str) -> str:
        """The business identity of the record, equal for the same item in another system."""
        parts: list[str] = []
        for column in self.layout.identity_columns:
            text = self.text(column, place)
            number = decimal_of(self.record.values[self.table.column_index(column) or 0], self.table.decimal_separator)
            part = format(number.normalize(), "f") if number is not None else "".join(filter(str.isalnum, text))
            if not part:
                raise refused("no_identity", f"{place}: identity column {column!r} is empty; name one that is filled")
            parts.append(part.casefold())
        return canonical_digest(sorted(parts))


@dataclass(frozen=True, slots=True)
class CheckedLine:
    line_id: str
    amount: Decimal
    #: Records added by the line, as ``source/record_key``.
    counted: tuple[str, ...]
    #: Everything that marks the loss of this line as the same loss as another line.
    keys: frozenset[str]


class RunData:
    """The sources of one run, read by the factory."""

    def __init__(
        self, data: DataSet, tables: dict[str, tuple[DataTable, ...]], layouts: Sequence[SourceLayout]
    ) -> None:
        self._data = data
        self._tables = tables
        self._layouts = {layout.source: layout for layout in layouts}

    def masked(self, text: str, declared: Sequence[FieldDeclaration] = ()) -> str:
        """Through the masking of the data: every value of a field not declared not personal is withheld."""
        masker = Masker.from_data(self._data, classify(self._data, declared))
        return active_masker().mask(masker.mask(text, "REPORT"), "REPORT")

    def has_columns(self, source: str, columns: Sequence[str]) -> bool:
        """Whether some table of the source has every one of the columns."""
        return any(
            all(table.column_index(name) is not None for name in columns) for table in self._tables.get(source, ())
        )

    def find(self, ref: RecordRef) -> FoundRecord:
        layout = self._layouts[ref.source]
        place = f"source {ref.source!r}"
        matches: list[tuple[DataTable, DataRecord]] = []
        keyed = False
        columns = (layout.key_column, *layout.extra_key_columns)
        for table in self._tables[ref.source]:
            indexes = [index for name in columns if (index := table.column_index(name)) is not None]
            if len(indexes) != len(columns):
                continue
            keyed = True
            matches.extend(
                (table, item)
                for item in table.records
                if ":".join(item.values[index].text.strip() for index in indexes) == ref.record_key
            )
        if not keyed:
            raise refused("column_missing", f"{place}: there is no key column {', '.join(columns)!r}")
        if not matches:
            raise refused("record_missing", f"{place}: no record with the key of a reference; check the key")
        if len(matches) > 1:
            raise refused("record_ambiguous", f"{place}: {len(matches)} records have one key; name a unique key column")
        table, record = matches[0]
        digest = record_digest(table, record)
        if digest != ref.content_digest:
            raise refused("record_changed", f"{record.pointer.describe()}: the record differs from the referenced one")
        return FoundRecord(table, record, layout, digest)


def run_sources(run: SandboxRunResult) -> dict[str, str]:
    """What the run received: fixture name to the digest of the bytes."""
    received: dict[str, str] = {}
    for observation in run.observations:
        for item in observation.inputs:
            if received.setdefault(item.fixture_ref, item.content_digest) != item.content_digest:
                raise refused("run_data", f"run {run.run_id}: source {item.fixture_ref!r} was handed over twice")
    return received


def read_run_data(
    inputs: CaseInputSource,
    run: SandboxRunResult,
    layouts: Sequence[SourceLayout],
    *,
    limits: ExportLimits | None = None,
) -> RunData:
    received = run_sources(run)
    wanted = {layout.source for layout in layouts}
    if outside := sorted(wanted - set(received)):
        raise refused(
            "outside_run", f"source {outside[0]!r} is not data of run {run.run_id}; use what the run received"
        )
    found = (
        inputs.resolve(
            tenant_id=run.tenant_id, workspace_id=run.workspace_id, scenario_id=run.scenario_id, fixture_refs=wanted
        )
        if wanted
        else {}
    )
    tables: dict[str, tuple[DataTable, ...]] = {}
    for layout in layouts:
        item = found.get(layout.source)
        if item is None or compute_sha256_content_digest(item.content) != received[layout.source]:
            raise refused("source_changed", f"source {layout.source!r} no longer has the bytes the run received")
        tables[layout.source] = _read(item.content, layout, received[layout.source], limits or ExportLimits())
    data = DataSet.sealed(
        tenant_id=run.tenant_id,
        workspace_id=run.workspace_id,
        mission_id=run.scenario_id,
        tables=tuple(table for group in tables.values() for table in group),
        totals=(),
    )
    return RunData(data, tables, layouts)


def _read(content: bytes, layout: SourceLayout, digest: str, limits: ExportLimits) -> tuple[DataTable, ...]:
    if layout.format == "CSV":
        return (
            read_csv(
                content,
                table=layout.source,
                source_id=layout.source,
                digest=digest,
                limits=limits,
                separator=layout.decimal_separator,
                delimiter=layout.delimiter,
            ),
        )
    reader = read_xlsx if layout.format == "XLSX" else read_invoice
    return reader(content, table=layout.source, source_id=layout.source, digest=digest, limits=limits)


def _currencies(found: FoundRecord, columns: Collection[str], place: str) -> set[str]:
    """What one record states: its currency column and the unit of its factor columns."""
    units = {
        unit
        for column in found.table.columns
        if column.name in columns
        for unit in column.units
        if len(unit) == 3 and unit.isalpha() and unit.isupper()
    }
    if found.layout.currency_column is not None:
        units.add(found.text(found.layout.currency_column, place))
    return units


def _term(
    data: RunData, by_key: dict[tuple[str, str], RecordRef], term: LossTerm, line_id: str, currency: str
) -> tuple[FoundRecord, Decimal]:
    """The record of the term and its product; every record that states a currency states this one."""
    found = data.find(by_key[(term.source, term.record_key)])
    place = f"line {line_id}, {found.record.pointer.describe()}"
    units = _currencies(found, term.factors, place)
    product = Decimal(1)
    for column in term.factors:
        product *= found.number(column, place)
    for factor in term.times:
        other = data.find(by_key[(factor.source, factor.record_key)])
        there = f"line {line_id}, {other.record.pointer.describe()}"
        units |= _currencies(other, (factor.column,), there)
        product *= other.number(factor.column, there)
    if not units or "" in units:
        raise refused("no_currency", f"{place}: the record states no currency; name the currency column")
    if len(units) > 1 or units != {currency}:
        stated = ", ".join(sorted(units))
        raise refused(
            "currency_mismatch",
            f"{place}: the record is in {stated} and the finding in {currency}; nothing is converted",
        )
    return found, product


def check_lines(
    data: RunData, refs: Sequence[RecordRef], lines: Sequence[LossLine], currency: str
) -> list[CheckedLine]:
    """Recompute every line from its records; refuse anything that is not exactly a loss."""
    by_key = {(ref.source, ref.record_key): ref for ref in refs}
    result: list[CheckedLine] = []
    seen: dict[str, str] = {}
    with localcontext(_EXACT):
        for line in lines:
            added = Decimal(0)
            taken = Decimal(0)
            lost = Decimal(0)
            counted: list[str] = []
            keys: set[str] = set()
            for term in line.terms:
                found, product = _term(data, by_key, term, line.line_id, currency)
                if term.sign == "MINUS":
                    taken += product
                    continue
                added += product
                if not term.context:
                    lost += product
                    name = f"{term.source}/{term.record_key}"
                    place = f"line {line.line_id}, {found.record.pointer.describe()}"
                    counted.append(name)
                    keys |= {f"record:{name}", f"content:{found.digest}", f"item:{found.identity(place)}"}
            if line.ceiling is not None:
                added = min(added, _term(data, by_key, line.ceiling, line.line_id, currency)[1])
            total = added - taken
            if total <= 0:
                raise refused("no_loss", f"line {line.line_id} adds up to {total}; a loss is above zero")
            bounded = line.ceiling is not None or any(term.context for term in line.terms)
            if bounded and total > lost:
                raise refused(
                    "exceeds_records",
                    f"line {line.line_id} states more than the records counted as lost hold; count the others too",
                )
            total = total.normalize()
            if int(total.as_tuple().exponent) < -_MAX_PLACES:
                raise refused("too_precise", f"line {line.line_id} has more than {_MAX_PLACES} decimal places")
            for key in keys:
                if seen.setdefault(key, line.line_id) != line.line_id:
                    raise refused(
                        "counted_twice",
                        f"lines {seen[key]} and {line.line_id} count the same item; merge them or name its identity",
                    )
            result.append(CheckedLine(line.line_id, total, tuple(counted), frozenset(keys)))
    return result


def exact_sum(lines: Sequence[CheckedLine]) -> Decimal:
    with localcontext(_EXACT):
        return sum((line.amount for line in lines), Decimal(0))


def require_keys_may_be_stored(data: RunData, refs: Sequence[RecordRef]) -> None:
    """A record key is stored as it stands, so it must not be a personal value."""
    for ref in refs:
        found = data.find(ref)
        for column in (found.layout.key_column, *found.layout.extra_key_columns):
            index = found.table.column_index(column) or 0
            values = [item.values[index].text for item in found.table.records]
            if detect_field(column, values) != "NONE":
                raise refused(
                    "personal_key",
                    f"source {ref.source!r}: key column {column!r} holds personal values; name a technical key",
                )
