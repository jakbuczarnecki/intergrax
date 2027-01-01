# © Artur Czarnecki. All rights reserved.

"""The report of one diagnostic run: every loss counted once, hypotheses never added (SFP-S8-02).

A line is the unit of counting. Two lines are the same loss when they add the same record, the same
record content or an item with the same business identity. The line with the smaller amount is
counted (a tie: by currency, finding and line), the other is listed with the line it was counted in,
so a loss is understated rather than counted twice. Totals are per currency and are never converted.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, localcontext
from typing import Annotated, ClassVar, Final, Literal

from agents.scenario_factory.contracts.base import (
    ArrayOf,
    CurrencyCode,
    Digest,
    Identifier,
    NonNegativeInt,
    SfxContractModel,
    SfxRecord,
    bounded,
)
from agents.scenario_factory.intake.environment import EnvironmentClass
from agents.scenario_factory.intake.masking import active_masker
from agents.scenario_factory.proof_level import require_proven

from .finding_check import CheckedLine
from .findings import AmountText, Confidence, DiagnosticFinding, Standing

FINDINGS_REPORT_SCHEMA_ID: Final = "sfx.diagnostic_findings_report.v1"
NOT_A_VALUE_CLAIM: Final = (
    "These are losses recomputed from the data of one diagnostic run. They are neither a value estimate nor "
    "realized value; data of a LAB run is synthetic and says nothing about real money."
)


class ReportedFinding(SfxContractModel):
    finding_id: Identifier
    finding_digest: Digest
    standing: Standing
    statement: Annotated[str, bounded(2000)]
    confidence: Confidence
    owner: Identifier


class ReportedLine(SfxContractModel):
    finding_id: Identifier
    line_id: Identifier
    currency: CurrencyCode
    amount: AmountText
    records: ArrayOf[Annotated[str, bounded(500)]]
    counted: bool
    #: ``finding/line`` that counted this loss; the line itself when ``counted``.
    counted_in: Annotated[str, bounded(520)]


class CurrencyTotal(SfxContractModel):
    currency: CurrencyCode
    #: May be longer than one amount: it is a sum of many.
    amount: Annotated[str, bounded(100)]
    lines: NonNegativeInt


class DiagnosticFindingsReport(SfxRecord):
    """The findings of one diagnostic run with the totals that may be shown."""

    SCHEMA_ID: ClassVar[str] = FINDINGS_REPORT_SCHEMA_ID

    schema_version: Literal["sfx.diagnostic_findings_report.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    scenario_id: Identifier
    run_id: Identifier
    environment_class: EnvironmentClass
    proof_level: Literal["TECHNICAL"]
    evidence_refs: ArrayOf[Annotated[str, bounded(200)]]
    findings: ArrayOf[ReportedFinding]
    lines: ArrayOf[ReportedLine]
    totals: ArrayOf[CurrencyTotal]
    statement: Annotated[str, bounded(500)]


def count_once(
    checked: Sequence[tuple[DiagnosticFinding, Sequence[CheckedLine]]],
) -> tuple[tuple[ReportedLine, ...], tuple[CurrencyTotal, ...]]:
    """Count each loss in one line only; the input order does not matter."""
    ordered = sorted(
        (
            (finding.loss.currency, line.amount, finding.finding_id, line.line_id, line)
            for finding, lines in checked
            if finding.loss is not None
            for line in lines
        ),
        key=lambda item: item[:4],
    )
    seen: dict[str, str] = {}
    reported: list[ReportedLine] = []
    sums: dict[str, tuple[Decimal, int]] = {}
    with localcontext(prec=200):
        for currency, amount, finding_id, line_id, line in ordered:
            here = f"{finding_id}/{line_id}"
            earlier = sorted(seen[key] for key in line.keys if key in seen)
            for key in line.keys:
                seen.setdefault(key, earlier[0] if earlier else here)
            if not earlier:
                total, number = sums.get(currency, (Decimal(0), 0))
                sums[currency] = (total + amount, number + 1)
            reported.append(
                ReportedLine(
                    finding_id=finding_id,
                    line_id=line_id,
                    currency=currency,
                    amount=format(amount, "f"),
                    records=line.counted,
                    counted=not earlier,
                    counted_in=earlier[0] if earlier else here,
                )
            )
    totals = tuple(
        CurrencyTotal(currency=currency, amount=format(total, "f"), lines=number)
        for currency, (total, number) in sorted(sums.items())
    )
    return tuple(sorted(reported, key=lambda item: (item.finding_id, item.line_id))), totals


def render_findings_report(report: DiagnosticFindingsReport) -> str:
    """Text for a reader: what was counted where, and what is only a hypothesis."""
    report.verify_digest()
    require_proven(report.SCHEMA_ID, report.model_dump(mode="json", by_alias=True))
    masker = active_masker()
    lines = [f"Diagnostic run {report.run_id} ({report.environment_class})"]
    for finding in report.findings:
        label = "Finding" if finding.standing == "FACT" else "Hypothesis (no amount)"
        text = " ".join(masker.mask(finding.statement, "REPORT").split())
        lines.append(f"{label} {finding.finding_id}: {text} [confidence {finding.confidence}; owner {finding.owner}]")
        for item in report.lines:
            if item.finding_id != finding.finding_id:
                continue
            fate = "counted" if item.counted else f"not counted again, counted in {item.counted_in}"
            lines.append(f"  {item.line_id}: {item.amount} {item.currency} from {', '.join(item.records)} ({fate})")
    lines.extend(f"Total {total.currency}: {total.amount} in {total.lines} lines" for total in report.totals)
    if not report.totals:
        lines.append("Total: no recomputed loss")
    lines.append(report.statement)
    return "\n".join(lines) + "\n"
