# © Artur Czarnecki. All rights reserved.

"""W5-01 report parts: receipts, cost and latency, ROI estimate, HTML report.

A value without a measurement stays ``None`` and is shown as NOT MEASURED; nothing is filled
in. The product computes the percentiles; they are stated only from 20 case runs on (MS-8).
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from typing import Any

from ..common.dataset import ReferenceDataset, bytes_digest
from ..common.oracle import OracleResult
from ..measurement.values import MIN_PERCENTILE_SAMPLES

NOT_MEASURED = "NOT MEASURED"


def cost_and_latency(run_report: Mapping[str, Any] | None, *, invoices: int) -> dict[str, Any]:
    """The numbers of the product's run report; an empty one stays ``None`` with its reason."""
    report = run_report or {}
    found = report.get("measurements") or {}
    runs = sum(item["status"] != "SKIPPED" for item in report.get("test_results", ()))
    absent = "no run report" if run_report is None else "the run report leaves it empty"
    not_measured: dict[str, str] = {}

    def stated(name: str, key: str, reason: str) -> Any:
        if found.get(key) is None:
            not_measured[name] = f"{absent}: {reason}"
        return found.get(key)

    def latency(name: str, key: str) -> Any:
        value = stated(name, key, "no case was timed")
        if value is not None and runs < MIN_PERCENTILE_SAMPLES:
            not_measured[name] = f"insufficient_samples: {runs} case runs"
            return None
        return value

    tokens = stated("tokens_total", "tokens_total", "no usage was recorded")
    cost = stated("cost_per_run_minor_units", "cost_minor_units", "no price source or no priced usage")
    return {
        "invoices": invoices,
        "case_runs": runs,
        "latency_p50_ms": latency("latency_p50_ms", "latency_p50_ms"),
        "latency_p95_ms": latency("latency_p95_ms", "latency_p95_ms"),
        "throughput_per_minute": stated("throughput_per_minute", "throughput_per_minute", "no case was timed"),
        "tokens_total": tokens,
        "cost_per_run_minor_units": cost,
        "currency": found.get("currency"),
        "not_measured": not_measured,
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
