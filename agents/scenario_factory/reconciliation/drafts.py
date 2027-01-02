# © Artur Czarnecki. All rights reserved.

"""The outcome of a case as input of the findings mechanism (SFP-S8-02), which recomputes it.

A calculation that is written over records becomes a fact with its amount. Where the amount cannot be
written that way (for example a billed line that covers two months), the draft is a hypothesis and
carries none: the amount stays in the outcome of the rule pack and is not presented as evidenced.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.discovery.finding_check import record_digest
from agents.scenario_factory.discovery.finding_service import FindingDraft
from agents.scenario_factory.discovery.findings import FactorRef, Loss, LossLine, LossTerm, RecordRef, SourceLayout

from .case import CASE_FILES, Case, Row
from .outcome import Calculation, Outcome, Term

_IDENTITY: Final = MappingProxyType({"contracts.csv": ("contract_id", "role", "valid_from")})
_NO_CURRENCY: Final = ("receipts.csv", "time_entries.csv")


def layouts_of(case: Case) -> Mapping[str, SourceLayout]:
    """One reading of every file of the case, the same for every finding of a run."""
    return {
        name: SourceLayout(
            source=name,
            format="CSV",
            key_column=shape.key[0],
            extra_key_columns=shape.key[1:],
            identity_columns=_IDENTITY.get(name, shape.key),
            currency_column=None if name in _NO_CURRENCY else "currency",
            delimiter=",",
        )
        for name, shape in CASE_FILES[case.kind].items()
    }


def _term(term: Term) -> LossTerm:
    return LossTerm(
        source=term.row.ref.file,
        record_key=term.row.record_key,
        sign=term.sign,
        factors=term.columns,
        times=tuple(FactorRef(source=r.ref.file, record_key=r.record_key, column=c) for r, c in term.others),
        context=term.context if term.sign == "PLUS" else False,
    )


def _rows(calculation: Calculation) -> list[Row]:
    terms = (*calculation.terms, *((calculation.ceiling,) if calculation.ceiling else ()))
    return [row for term in terms for row in (term.row, *(other for other, _ in term.others))]


def _bounded_by_records(calculation: Calculation) -> bool:
    """The findings mechanism takes no amount above what the records counted as lost hold."""
    lost = sum((t.product() for t in calculation.terms if t.sign == "PLUS" and not t.context), start=0)
    return calculation.amount <= lost


def finding_drafts(case: Case, outcome: Outcome, *, owner: str) -> tuple[FindingDraft, ...]:
    layouts = layouts_of(case)
    by_ref = {row.ref: row for rows in case.rows.values() for row in rows}
    drafts: list[FindingDraft] = []
    for calculation in outcome.calculations:
        fact = bool(calculation.terms) and _bounded_by_records(calculation)
        rows = _rows(calculation) if fact else [by_ref[ref] for ref in calculation.records]
        used = {(row.ref.file, row.record_key): row for row in rows}
        refs = tuple(
            RecordRef(source=file, record_key=key, content_digest=record_digest(row.table, row.record))
            for (file, key), row in sorted(used.items())
        )
        names = [ref.text() for ref in calculation.records]
        identity = canonical_digest([list(calculation.kinds), names]).removeprefix("sha256:")
        loss = None
        if fact:
            line = LossLine(
                line_id="L1",
                terms=tuple(_term(t) for t in calculation.terms),
                ceiling=_term(calculation.ceiling) if calculation.ceiling else None,
            )
            amount = format(calculation.amount.normalize(), "f")
            loss = Loss(amount=amount, currency=case.currency, lines=(line,))
        drafts.append(
            FindingDraft(
                finding_id=f"rec-{identity[:32]}",
                statement=f"{' and '.join(calculation.kinds)} on {', '.join(names)}"[:2000],
                confidence="HIGH" if fact else "MEDIUM",
                owner=owner,
                layouts=tuple(layouts[name] for name in sorted({file for file, _ in used})),
                record_refs=refs,
                loss=loss,
            )
        )
    return tuple(drafts)
