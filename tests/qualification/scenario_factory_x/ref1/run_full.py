# © Artur Czarnecki. All rights reserved.

"""SFS-W5-01 REF-1 full qualification: three-way matching, report, costs and the dossier.

``python -m tests.qualification.scenario_factory_x.ref1.run_full qualify``

Today it refuses. The report parts are ``reporting``; three-way is fixed here and a run that
reports ``TWO_WAY_ONLY`` cannot pass.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agents.scenario_factory.dossier.models import DossierRequest

from ..common.dataset import ReferenceDataset
from ..common.driver import StudioDriver, record_ref
from ..common.oracle import summarize
from ..common.preconditions import missing_preconditions
from ..common.run_bundle import RunBundle, TreeReader, read_tree_state
from .common_run import GATES, NOTICE, REPO_ROOT, refuse
from .flow import SCENARIO, TENANT, WORKSPACE
from .oracles import Matching, evaluate, extraction_accuracy
from .outputs import CaseRun
from .reporting import Measurement, cost_and_latency, html_report, receipts, roi_estimate
from .run_assisted import NOT_WIRED

MATCHING: Matching = "THREE_WAY"
TASKS = ("SFS-W2-10", "SFS-W2-12", "SFS-W3-01", "SFS-W4-02", "SFS-W4-04", "SFS-W4-05")
DECISIONS = ("OD-SFX-07",)


def missing(repo_root: Path, *, accuracy_target_bp: int | None, tree_state: TreeReader = read_tree_state) -> list[str]:
    found = missing_preconditions(repo_root, records=(*GATES, *TASKS), decisions=DECISIONS, tree_state=tree_state)
    if accuracy_target_bp is None or not 0 < accuracy_target_bp <= 10_000:
        found.append("accuracy target: the signed OD-SFX-07 value was not given (--accuracy-target-bp)")
    return [*found, NOT_WIRED]


def write_report(
    bundle: RunBundle,
    dataset: ReferenceDataset,
    runs: Mapping[str, CaseRun],
    measurements: Sequence[Measurement],
    *,
    data_source: str,
    accuracy_target_bp: int | None,
    roi_inputs: Mapping[str, Any] | None = None,
) -> str:
    """Receipts, oracles, accuracy, cost and latency, ROI and the HTML report of one run."""
    oracles = evaluate(dataset, runs, matching=MATCHING)
    accuracy = extraction_accuracy(dataset, runs, data_source=data_source, target_bp=accuracy_target_bp)
    costs = cost_and_latency(measurements)
    cost = costs["cost_per_run_minor_units"]
    stated = dict(roi_inputs or {})
    roi = roi_estimate(
        invoices_per_month=stated.get("invoices_per_month"),
        manual_minutes_per_invoice=stated.get("manual_minutes_per_invoice"),
        hourly_cost_minor_units=stated.get("hourly_cost_minor_units"),
        cost_per_invoice_minor_units=None if cost is None else cost / len(measurements),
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


def assemble_dossier(driver: StudioDriver, records: Mapping[str, Any], *, run_id: str) -> Any:
    """Ask the product for its admission dossier; its own list of missing parts is kept."""
    report = records.get("run_report")
    integration = records.get("integration_plan")
    request = DossierRequest.sealed(
        tenant_id=TENANT,
        workspace_id=WORKSPACE,
        scenario_id=SCENARIO,
        engineering_job_ref=record_ref(records["job"], "sfx.engineering_job_record.v1"),
        integration_plan_ref=record_ref(integration, "sfx.integration_setup_plan.v1") if integration else None,
        qualification_record_refs=(),
        mission_id="mission-1",
        candidate_id="candidate-1",
        run_id=run_id if report else None,
        report_refs=(record_ref(report, "sfx.scenario_run_report.v1"),) if report else (),
        adversarial_result_refs=(),
    ).model_dump(mode="json")
    request.pop("workspace_id")
    reply = driver.call("dossier_assemble", request, scoped=False)
    return reply.body.get("record", reply.body)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    qualify = commands.add_parser("qualify")
    qualify.add_argument("--accuracy-target-bp", type=int)
    args = parser.parse_args(argv)
    return refuse("SFS-W5-01", missing(REPO_ROOT, accuracy_target_bp=args.accuracy_target_bp))


if __name__ == "__main__":
    raise SystemExit(main())
