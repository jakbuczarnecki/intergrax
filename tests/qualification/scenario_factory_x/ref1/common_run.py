# © Artur Czarnecki. All rights reserved.

"""Shared steps of the REF-1 runners: refusal, evaluation of one flow, the development stack."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..common.dataset import ReferenceDataset
from ..common.driver import (
    ConsoleHumanActions,
    FlowResult,
    HttpTransport,
    HumanActions,
    HumanStep,
    ScriptedHumanActions,
    StudioDriver,
)
from ..common.oracle import summarize
from ..common.run_bundle import RunBundle, read_tree_state
from .dataset import build_dataset
from .flow import APPROVER, OPERATOR, PLANNED_CASE_IDS, SCENARIO, TENANT, WORKSPACE, flow_inputs
from .oracles import Matching, budget_check, evaluate, extraction_accuracy
from .outputs import runs_from_sandbox

REPO_ROOT = Path(__file__).resolve().parents[4]
GATES = ("GATE-SFX-ENTRY", "GATE-INTELLIGENCE-CONSUME", "GATE-SEF-CONSUME")
NOTICE = "Development check or preparation output: not a qualification run, evidence, verdict or acceptance."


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
    summary = {
        "notice": NOTICE,
        "stopped_at": flow.stopped_at,
        "stop_code": flow.stop_code,
        "matching": matching,
        "planned_case_ids": list(PLANNED_CASE_IDS),
        "cases_in_dataset": len(dataset.cases),
        "cases_with_outcome": sum(run.output is not None for run in runs.values()),
        "product_business_verdict": (flow.records.get("verdict") or {}).get("overall"),
        "oracle_summary": summarize(oracles),
        "accuracy_judgement": accuracy["judgement"],
    }
    bundle.add_json("summary.json", summary)
    return summary


def development_baseline(*, run_id: str, port: int, pg_port: int, person: bool) -> int:
    """The deterministic baseline on a throwaway LAB stack, sealed as a development check."""
    from ..common.lab import grant_principals, lab_environment, studio_host, throwaway_postgres

    humans: HumanActions = (
        ConsoleHumanActions()
        if person
        else ScriptedHumanActions(
            {
                HumanStep.APPROVE_BLUEPRINT: f"{TENANT}:{APPROVER}",
                HumanStep.SUBMIT_ENGINEERING: f"{TENANT}:{OPERATOR}",
            }
        )
    )
    bundle = RunBundle.create(
        REPO_ROOT,
        run_id,
        read_tree_state(REPO_ROOT).head_sha,
        engineering_mode="DETERMINISTIC_SCAFFOLD",
        purpose="DEVELOPMENT_CHECK",
        human_actions=humans.kind,
    )
    dataset = build_dataset()
    # A short path: the scaffold tree nests deeply and Windows limits path length.
    with tempfile.TemporaryDirectory(prefix="r1", ignore_cleanup_errors=True) as scratch:
        directory = Path(scratch)
        host_log = directory / "host.log"
        with throwaway_postgres(directory, port=pg_port) as dsn:
            env = lab_environment(REPO_ROOT, directory, dsn=dsn, tenant_id=TENANT)
            grant_principals(REPO_ROOT, env, tenant_id=TENANT, workspace_id=WORKSPACE,
                             members=(OPERATOR, APPROVER), approvers=(OPERATOR, APPROVER))  # fmt: skip
            with studio_host(REPO_ROOT, env, port=port, log_path=host_log) as base_url:
                driver = StudioDriver(
                    HttpTransport(base_url),
                    workspace_id=WORKSPACE,
                    scenario_id=SCENARIO,
                    operator_token=f"{TENANT}:{OPERATOR}",
                    humans=humans,
                )
                flow = driver.run_flow(flow_inputs(dataset, run_id=run_id))
        bundle.add_artifact("host.log", host_log.read_bytes())
    bundle.add_json("trace.json", driver.trace)
    summary = write_evaluation(bundle, dataset, flow, matching="TWO_WAY_ONLY")
    digest = bundle.seal()
    print(json.dumps({**summary, "bundle": str(bundle.directory), "bundle_digest": digest}, indent=1))
    return 0
