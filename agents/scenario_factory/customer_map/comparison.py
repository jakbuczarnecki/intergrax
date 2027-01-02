# © Artur Czarnecki. All rights reserved.

"""Compares the losses of an earlier and a later diagnosis; a pure function of sightings and run data."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from decimal import Decimal, localcontext

from ..discovery.errors import DiscoveryError
from ..discovery.finding_check import RunData, read_run_data, run_sources
from ..discovery.findings import DiagnosticFinding, RecordRef, SourceLayout
from ..execution.models import SandboxRunResult
from ..intake import ExportRefused, IntakeRefused
from ..portfolio.build import Seen, join
from ..portfolio.contracts import Amount, OpportunitySighting, PortfolioFinding
from ..testplan import CaseInputSource
from .contracts import DeltaItem, DeltaStatus

#: The codes by which a source shows that it does not hold a record as it is now.
_ABSENT = frozenset({"sfx.finding.record_missing", "sfx.finding.record_changed", "sfx.finding.column_missing"})


class ReceivedData:
    """The sources one run received, read by the layout of a finding.

    A released source keeps its bytes for good, so a newer export has another id: sources are matched by what
    the layout can read, never by their name alone.
    """

    def __init__(self, inputs: CaseInputSource, run: SandboxRunResult) -> None:
        self._inputs = inputs
        self._run = run
        self._names = sorted(run_sources(run))

    def covers(self, layout: SourceLayout) -> bool:
        """Whether the run received an export that has the key and identity columns of the layout."""
        columns = (layout.key_column, *layout.extra_key_columns, *layout.identity_columns)
        return any(data is not None and data.has_columns(name, columns) for name, data in self._parsed(layout))

    def holds(self, finding: DiagnosticFinding) -> bool | None:
        """``True``: every record was there unchanged. ``False``: one was not. ``None``: cannot be told."""
        layouts = {layout.source: layout for layout in finding.layouts}
        answers = [self._holds_record(layouts[ref.source], ref) for ref in finding.record_refs]
        if False in answers:
            return False
        return None if None in answers else True

    def _holds_record(self, layout: SourceLayout, ref: RecordRef) -> bool | None:
        unknown = False
        for name, data in self._parsed(layout):
            if data is None:
                unknown = True
                continue
            try:
                data.find(ref.model_copy(update={"source": name}))
                return True
            except DiscoveryError as error:
                unknown = unknown or error.code not in _ABSENT
        return None if unknown else False

    def _parsed(self, layout: SourceLayout) -> Iterator[tuple[str, RunData | None]]:
        """Each source the layout can parse; ``None`` for one that cannot be read at all."""
        for name in self._names:
            try:
                yield name, read_run_data(self._inputs, self._run, [layout.model_copy(update={"source": name})])
            except ExportRefused:
                continue  # Another kind of export: the layout does not parse it.
            except (DiscoveryError, IntakeRefused):
                yield name, None


def compare_losses(
    earlier: OpportunitySighting,
    later: OpportunitySighting,
    *,
    same_rules: bool,
    earlier_data: ReceivedData,
    later_data: ReceivedData,
    findings: Sequence[DiagnosticFinding],
) -> tuple[DeltaItem, ...]:
    """``findings`` are those of both runs; one group of shared loss keys gives one item."""
    by_digest = {item.canonical_digest: item for item in findings}
    items: list[DeltaItem] = []
    for group in join((earlier, later)):
        old = [item for item in group if item.sighting.run_id == earlier.run_id]
        new = [item for item in group if item.sighting.run_id == later.run_id]
        old_amounts, new_amounts = _amounts(old), _amounts(new)
        status, reason = _status(old, new, old_amounts, new_amounts, same_rules, earlier_data, later_data, by_digest)
        items.append(
            DeltaItem(
                status=status,
                reason=reason,
                earlier_findings=_findings(old),
                later_findings=_findings(new),
                earlier_amounts=old_amounts,
                later_amounts=new_amounts,
            )
        )
    return tuple(sorted(items, key=lambda item: item.model_dump_json()))


def _status(
    old: Sequence[Seen],
    new: Sequence[Seen],
    old_amounts: tuple[Amount, ...],
    new_amounts: tuple[Amount, ...],
    same_rules: bool,
    earlier_data: ReceivedData,
    later_data: ReceivedData,
    by_digest: dict[str, DiagnosticFinding],
) -> tuple[DeltaStatus, str]:
    if old and new and _values(old_amounts) == _values(new_amounts):
        return "STILL_THERE", "both runs state the loss with the same amounts"
    if not same_rules:
        return "NOT_COMPARABLE", "the runs used different rules, so the difference may come from the rules"
    if old and new:
        return "CHANGED", "both runs state the loss, with different amounts"
    found = [by_digest.get(item.line.finding_digest) for item in (old or new)]
    known = [item for item in found if item is not None]
    if len(known) != len(found):
        return "NOT_COMPARABLE", "a finding of this loss changed since its run was taken in; take the run in again"
    if old:
        if not all(later_data.covers(layout) for item in known for layout in item.layouts):
            return "NOT_COMPARABLE", "the later run received no export for a source of this loss; absence shows nothing"
        return "GONE", "the later run received such exports and did not find the loss; this is not a recovered amount"
    held = [earlier_data.holds(item) for item in known]
    if any(item is False for item in held):
        return "NEW", "records of this loss were not in the earlier data"
    if any(item is None for item in held):
        return "NOT_COMPARABLE", "the earlier data cannot be read, so it cannot be shown that the loss is new"
    return "NOT_COMPARABLE", "the records were already in the earlier data; overlapping data is not counted as new"


def _amounts(group: Sequence[Seen]) -> tuple[Amount, ...]:
    sums: dict[str, Decimal] = {}
    with localcontext(prec=200):
        for item in group:
            if item.line.counted:
                currency = item.line.currency
                sums[currency] = sums.get(currency, Decimal(0)) + Decimal(item.line.amount)
    return tuple(Amount(currency=code, amount=format(total, "f")) for code, total in sorted(sums.items()))


def _values(amounts: Sequence[Amount]) -> list[tuple[str, Decimal]]:
    return [(item.currency, Decimal(item.amount)) for item in amounts]


def _findings(group: Sequence[Seen]) -> tuple[PortfolioFinding, ...]:
    found = {
        (item.sighting.scenario_id, item.sighting.run_id, item.line.finding_id, item.line.line_id): PortfolioFinding(
            scenario_id=item.sighting.scenario_id,
            run_id=item.sighting.run_id,
            finding_id=item.line.finding_id,
            finding_digest=item.line.finding_digest,
            line_id=item.line.line_id,
        )
        for item in group
    }
    return tuple(found[key] for key in sorted(found))
