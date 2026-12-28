# © Artur Czarnecki. All rights reserved.

"""Shared steps of the REF-1 runners: refusal, evaluation of one flow, the development stack."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..common.dataset import ReferenceDataset
from ..common.driver import FlowResult
from ..common.oracle import summarize
from ..common.run_bundle import RunBundle
from ..common.runs import NOTICE, drive_baseline
from .dataset import build_dataset
from .flow import APPROVER, flow_inputs
from .oracles import Matching, budget_check, evaluate, extraction_accuracy
from .outputs import runs_from_sandbox
from .reporting import cost_and_latency

REPO_ROOT = Path(__file__).resolve().parents[4]
GATES = ("GATE-SFX-ENTRY", "GATE-INTELLIGENCE-CONSUME", "GATE-SEF-CONSUME")


def refuse(runner: str, missing: Sequence[str]) -> int:
    print(json.dumps({"runner": runner, "status": "REFUSED", "result": "INSUFFICIENT_EVIDENCE",
                      "missing": list(missing)}, indent=1))  # fmt: skip
    return 2


def write_evaluation(
    bundle: RunBundle, dataset: ReferenceDataset, flow: FlowResult, *, matching: Matching
) -> dict[str, Any]:
    """Judge what the product produced; everything it did not produce stays unjudged."""
    sandbox = flow.records.get("sandbox") or {}
    runs = runs_from_sandbox(sandbox)
    oracles = evaluate(dataset, runs, matching=matching)
    accuracy = extraction_accuracy(dataset, runs, data_source=str(sandbox.get("canonical_digest", "no sandbox run")))
    bundle.add_json("flow_records.json", flow.records)
    described = {
        "dataset_id": dataset.dataset_id,
        "version": dataset.version,
        "digest": dataset.digest,
        "cases": [case.case_id for case in dataset.cases],
    }
    bundle.add_json("dataset.json", described)
    bundle.add_json("oracles.json", [item.to_json() for item in oracles])
    bundle.add_json("budget_check.json", budget_check(dataset, runs, matching=matching).to_json())
    bundle.add_json("accuracy.json", accuracy)
    costs = cost_and_latency(flow.records.get("run_report"), invoices=len(dataset.cases))
    bundle.add_json("cost_latency.json", costs)
    summary = {
        "notice": NOTICE,
        "stopped_at": flow.stopped_at,
        "stop_code": flow.stop_code,
        "matching": matching,
        "planned_case_ids": [case.case_id for case in dataset.cases],
        "cases_in_dataset": len(dataset.cases),
        # PERFORMANCE repeats are in the sandbox run too; only dataset cases are counted here.
        "cases_with_outcome": sum(
            case.case_id in runs and runs[case.case_id].output is not None for case in dataset.cases
        ),
        "product_business_verdict": (flow.records.get("verdict") or {}).get("overall"),
        "oracle_summary": summarize(oracles),
        "accuracy_judgement": accuracy["judgement"],
    }
    bundle.add_json("summary.json", summary)
    return summary


def development_baseline(*, run_id: str, port: int, pg_port: int, person: bool) -> int:
    """The deterministic baseline on a throwaway LAB stack, sealed as a development check."""
    dataset = build_dataset()
    return drive_baseline(
        REPO_ROOT,
        flow_inputs(dataset, run_id=run_id),
        approver=APPROVER,
        port=port,
        pg_port=pg_port,
        person=person,
        write=lambda bundle, flow: write_evaluation(bundle, dataset, flow, matching="TWO_WAY_ONLY"),
    )
