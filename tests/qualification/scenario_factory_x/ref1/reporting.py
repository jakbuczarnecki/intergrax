# © Artur Czarnecki. All rights reserved.

"""W5-01 report parts: receipts, cost and latency, ROI estimate, HTML report.

A value without a measurement stays ``None`` and is shown as NOT MEASURED; nothing is filled
in. Percentiles are nearest rank and need 20 samples (MS-8).
"""

from __future__ import annotations

import html
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..common.dataset import ReferenceDataset, bytes_digest
from ..common.oracle import OracleResult

MIN_PERCENTILE_SAMPLES = 20
NOT_MEASURED = "NOT MEASURED"


@dataclass(frozen=True)
class Measurement:
    """One invoice, from the product's usage and runtime records."""

    case_id: str
    latency_ms: int | None = None
    total_tokens: int | None = None
    cost_minor_units: int | None = None


def percentile(values: Sequence[int], rank: int) -> int | str:
    if len(values) < MIN_PERCENTILE_SAMPLES:
        return "insufficient_samples"
    ordered = sorted(values)
    return ordered[math.ceil(rank / 100 * len(ordered)) - 1]


def cost_and_latency(measurements: Sequence[Measurement]) -> dict[str, Any]:
    latency = [m.latency_ms for m in measurements if m.latency_ms is not None]
    tokens = [m.total_tokens for m in measurements if m.total_tokens is not None]
    costs = [m.cost_minor_units for m in measurements if m.cost_minor_units is not None]
    complete = bool(measurements)
    return {
        "invoices": len(measurements),
        "latency_samples": len(latency),
        "latency_p50_ms": percentile(latency, 50),
        "latency_p95_ms": percentile(latency, 95),
        "tokens_per_invoice": round(sum(tokens) / len(tokens))
        if complete and len(tokens) == len(measurements)
        else None,
        "cost_per_run_minor_units": sum(costs) if complete and len(costs) == len(measurements) else None,
    }


def roi_estimate(
    *,
    invoices_per_month: int | None,
    manual_minutes_per_invoice: int | None,
    hourly_cost_minor_units: int | None,
    cost_per_invoice_minor_units: float | None,
    assumptions_owner: str | None,
) -> dict[str, Any]:
    """An estimate from a business owner's stated assumptions; without them there is none."""
    given = (invoices_per_month, manual_minutes_per_invoice, hourly_cost_minor_units)
    if None in given or cost_per_invoice_minor_units is None or not assumptions_owner:
        return {
            "status": "NOT ESTIMATED",
            "needs": "volume, manual effort, hourly cost (business owner) and measured cost",
        }
    assert invoices_per_month is not None and manual_minutes_per_invoice is not None
    assert hourly_cost_minor_units is not None
    manual = invoices_per_month * manual_minutes_per_invoice * hourly_cost_minor_units / 60
    automated = invoices_per_month * cost_per_invoice_minor_units
    return {
        "status": "ESTIMATE",
        "assumptions_owner": assumptions_owner,
        "monthly_manual_cost_minor_units": round(manual),
        "monthly_run_cost_minor_units": round(automated),
        "monthly_difference_minor_units": round(manual - automated),
        "not_included": "human review of exceptions, operation and change cost",
    }


def receipts(dataset: ReferenceDataset) -> list[dict[str, str]]:
    """The fulfilment proof each case was given, by digest."""
    return [
        {"case_id": case.case_id, "goods_receipts_digest": bytes_digest(case.inputs["goods_receipts.json"])}
        for case in dataset.cases
    ]


def _rows(mapping: Mapping[str, Any]) -> str:
    rows = []
    for key, value in mapping.items():
        shown = html.escape(str(NOT_MEASURED if value is None else value))
        rows.append(f"<tr><th>{html.escape(str(key))}</th><td>{shown}</td></tr>")
    return "".join(rows)


def html_report(
    *,
    header: Mapping[str, Any],
    oracles: Sequence[OracleResult],
    accuracy: Mapping[str, Any],
    costs: Mapping[str, Any],
    roi: Mapping[str, Any],
) -> str:
    verdicts = "".join(
        f"<tr><th>{html.escape(item.oracle_id)}</th><td>{item.result}</td><td>{html.escape(item.reason)}</td></tr>"
        for item in oracles
    )
    summary = {key: value for key, value in accuracy.items() if key != "trace"}
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>REF-1 report</title>'
        "<h1>REF-1 report - NOT PRODUCTION</h1>"
        f"<h2>Run</h2><table>{_rows(header)}</table>"
        f"<h2>Oracles</h2><table>{verdicts}</table>"
        f"<h2>Extraction accuracy</h2><table>{_rows(summary)}</table>"
        f"<h2>Cost and latency</h2><table>{_rows(costs)}</table>"
        f"<h2>ROI</h2><table>{_rows(roi)}</table></html>"
    )
