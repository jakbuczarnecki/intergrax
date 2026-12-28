# © Artur Czarnecki. All rights reserved.

"""SFS-W5-01 REF-1 full qualification: three-way matching, report, costs and the dossier.

``python -m tests.qualification.scenario_factory_x.ref1.run_full qualify
--accuracy-target-bp N --run-id ID --base-url http://127.0.0.1:PORT``

Today it refuses. The report parts are ``reporting``; three-way is fixed here and a run that
reports ``TWO_WAY_ONLY`` cannot pass.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..common.dataset import ReferenceDataset
from ..common.driver import FlowResult
from ..common.oracle import summarize
from ..common.preconditions import missing_preconditions
from ..common.run_bundle import RunBundle, TreeReader, read_tree_state
from ..common.runs import drive_agentic
from .common_run import GATES, NOTICE, REPO_ROOT, refuse
from .dataset import build_dataset
from .flow import flow_inputs
from .oracles import Matching, evaluate, extraction_accuracy
from .outputs import CaseRun, runs_from_sandbox
from .reporting import cost_and_latency, html_report, receipts, roi_estimate

MATCHING: Matching = "THREE_WAY"
TASKS = ("SFS-W2-10", "SFS-W2-12", "SFS-W3-01", "SFS-W4-02", "SFS-W4-04", "SFS-W4-05")
DECISIONS = ("OD-SFX-07",)


def missing(
    repo_root: Path,
    *,
    accuracy_target_bp: int | None,
    tree_state: TreeReader = read_tree_state,
    base_url: str | None = None,
) -> list[str]:
    found = missing_preconditions(
        repo_root, records=(*GATES, *TASKS), decisions=DECISIONS, tree_state=tree_state, base_url=base_url
    )
    if accuracy_target_bp is None or not 0 < accuracy_target_bp <= 10_000:
        found.append("accuracy target: the signed OD-SFX-07 value was not given (--accuracy-target-bp)")
    return found


def write_report(
    bundle: RunBundle,
    dataset: ReferenceDataset,
    runs: Mapping[str, CaseRun],
    run_report: Mapping[str, Any] | None,
    *,
    data_source: str,
    accuracy_target_bp: int | None,
    roi_inputs: Mapping[str, Any] | None = None,
) -> str:
    """Receipts, oracles, accuracy, cost and latency, ROI and the HTML report of one run."""
    oracles = evaluate(dataset, runs, matching=MATCHING)
    accuracy = extraction_accuracy(dataset, runs, data_source=data_source, target_bp=accuracy_target_bp)
    costs = cost_and_latency(run_report, invoices=len(dataset.cases))
    cost = costs["cost_per_run_minor_units"]
    stated = dict(roi_inputs or {})
    roi = roi_estimate(
        invoices_per_month=stated.get("invoices_per_month"),
        manual_minutes_per_invoice=stated.get("manual_minutes_per_invoice"),
        hourly_cost_minor_units=stated.get("hourly_cost_minor_units"),
        cost_per_invoice_minor_units=None if cost is None or not costs["case_runs"] else cost / costs["case_runs"],
        assumptions_owner=stated.get("assumptions_owner"),
    )
    bundle.add_json("receipts.json", receipts(dataset))
    bundle.add_json("oracles.json", [item.to_json() for item in oracles])
    bundle.add_json("accuracy.json", accuracy)
    bundle.add_json("cost_latency.json", costs)
    bundle.add_json("roi.json", roi)
    header = {"run_id": bundle.run_id, "matching": MATCHING, "dataset_digest": dataset.digest,
              "oracle_summary": summarize(oracles), "notice": NOTICE}  # fmt: skip
    page = html_report(header=header, oracles=oracles, accuracy=accuracy, costs=costs, roi=roi)
    return bundle.add_artifact("report.html", page.encode("utf-8"))


def write_full(
    bundle: RunBundle, dataset: ReferenceDataset, flow: FlowResult, *, accuracy_target_bp: int
) -> dict[str, Any]:
    """The report of one driven flow; cost and latency are those of the product's run report."""
    sandbox = flow.records.get("sandbox") or {}
    bundle.add_json("flow_records.json", flow.records)
    write_report(
        bundle,
        dataset,
        runs_from_sandbox(sandbox),
        flow.records.get("run_report"),
        data_source=str(sandbox.get("canonical_digest", "no sandbox run")),
        accuracy_target_bp=accuracy_target_bp,
    )
    summary = {
        "notice": NOTICE,
        "stopped_at": flow.stopped_at,
        "stop_code": flow.stop_code,
        "matching": MATCHING,
        "result": "INSUFFICIENT_EVIDENCE",
    }
    bundle.add_json("summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    qualify = commands.add_parser("qualify")
    qualify.add_argument("--accuracy-target-bp", type=int)
    qualify.add_argument("--run-id")
    qualify.add_argument("--base-url")
    args = parser.parse_args(argv)
    found = missing(REPO_ROOT, accuracy_target_bp=args.accuracy_target_bp, base_url=args.base_url)
    found += [f"input --{n.replace('_', '-')}" for n in ("run_id", "base_url") if not getattr(args, n)]
    if found:
        return refuse("SFS-W5-01", found)
    dataset = build_dataset()
    return drive_agentic(
        REPO_ROOT,
        flow_inputs(dataset, run_id=args.run_id),
        base_url=args.base_url,
        write=lambda bundle, flow: write_full(bundle, dataset, flow, accuracy_target_bp=args.accuracy_target_bp),
        dossier=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
