# © Artur Czarnecki. All rights reserved.

"""Shared frame of a flow run: what its bundle keeps, the dossier, the two ways of driving.

``drive_agentic`` is the run with a person against a host the person started; the caller checks
the preconditions before it. ``drive_baseline`` is the development check of the deterministic
scaffold on a throwaway LAB stack; it counts for nothing and its bundle says so.
"""

from __future__ import annotations

import argparse
import getpass
import json
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
from agents.scenario_factory.dossier.models import DossierRequest

from .doubles import DOUBLES_ROUTE
from .driver import (
    ConsoleHumanActions,
    FlowInputs,
    FlowResult,
    HttpTransport,
    HumanActions,
    HumanStep,
    ScriptedHumanActions,
    StudioDriver,
    record_ref,
)
from .preconditions import missing_preconditions
from .run_bundle import RunBundle, read_tree_state

NOTICE = "Development check or preparation output: not a qualification run, evidence, verdict or acceptance."
NO_LIFECYCLE = "the lifecycle stream was not read: no public operation returns it"
LIFECYCLE_ROUTE = "/lab/lifecycle"

#: Writes what the scenario judges from the flow and returns the summary of the run.
FlowWriter = Callable[[RunBundle, FlowResult], Mapping[str, Any]]


def record_flow(bundle: RunBundle, driver: StudioDriver, flow: FlowResult) -> None:
    """Every product record is one artifact of its own, so ``measurement`` can read it."""
    bundle.add_json("trace.json", driver.trace)
    for name, record in flow.records.items():
        if isinstance(record, Mapping) and "schema_version" in record:
            bundle.add_json(f"records/{name}.json", record)
    for number, event in enumerate(flow.lifecycle or (), start=1):
        bundle.add_json(f"lifecycle/{number:04d}.json", event)
    status = {"recorded": flow.lifecycle is not None, "reason": None if flow.lifecycle is not None else NO_LIFECYCLE}
    bundle.add_json("lifecycle_status.json", status)


def assemble_dossier(driver: StudioDriver, inputs: FlowInputs, records: Mapping[str, Any]) -> Any:
    """Ask the product for its admission dossier; its own list of missing parts is kept."""
    if "job" not in records:
        return None
    report = records.get("run_report")
    integration = records.get("integration_plan")
    request = DossierRequest.sealed(
        tenant_id=inputs.tenant_id,
        workspace_id=inputs.workspace_id,
        scenario_id=inputs.scenario_id,
        engineering_job_ref=record_ref(records["job"], "sfx.engineering_job_record.v1"),
        integration_plan_ref=record_ref(integration, "sfx.integration_setup_plan.v1") if integration else None,
        qualification_record_refs=(),
        mission_id=inputs.mission_id,
        candidate_id=inputs.candidate_id,
        run_id=inputs.run_id if report else None,
        report_refs=(record_ref(report, "sfx.scenario_run_report.v1"),) if report else (),
        adversarial_result_refs=(),
    ).model_dump(mode="json")
    reply = driver.call("dossier_assemble", request, scoped=False)
    return reply.body.get("record", reply.body)


def console_driver(base_url: str, inputs: FlowInputs, humans: HumanActions) -> StudioDriver:
    return StudioDriver(
        HttpTransport(base_url),
        workspace_id=inputs.workspace_id,
        scenario_id=inputs.scenario_id,
        operator_token=getpass.getpass(f"token of {inputs.tenant_id}:{inputs.operator_principal}: "),
        humans=humans,
    )


def drive_agentic(
    repo_root: Path,
    inputs: FlowInputs,
    *,
    base_url: str,
    write: FlowWriter,
    dossier: bool = False,
) -> int:
    """One agentic run with a person. The exit code is never 0: the runner decides nothing."""
    humans = ConsoleHumanActions()
    bundle = RunBundle.create(
        repo_root, inputs.run_id, read_tree_state(repo_root).head_sha,
        engineering_mode="AGENTIC_ENGINEERING", purpose="QUALIFICATION_RUN", human_actions=humans.kind,
    )  # fmt: skip
    driver = console_driver(base_url, inputs, humans)
    flow = driver.run_agentic_flow(inputs)
    record_flow(bundle, driver, flow)
    summary = dict(write(bundle, flow))
    if dossier:
        bundle.add_json("dossier.json", assemble_dossier(driver, inputs, flow.records))
    digest = bundle.seal()
    print(json.dumps({**summary, "bundle": str(bundle.directory), "bundle_digest": digest}, indent=1))
    return 2


@contextmanager
def _keeping(bundle: RunBundle, host_log: Path) -> Iterator[None]:
    try:
        yield
    finally:
        if host_log.exists():
            bundle.add_artifact("host.log", host_log.read_bytes())


def drive_baseline(
    repo_root: Path,
    inputs: FlowInputs,
    *,
    approver: str,
    port: int,
    pg_port: int,
    person: bool,
    write: FlowWriter,
) -> int:
    """The deterministic baseline on a throwaway LAB stack, sealed as a development check."""
    from .lab import grant_principals, lab_environment, studio_host, throwaway_postgres

    tenant, operator = inputs.tenant_id, inputs.operator_principal
    humans: HumanActions = (
        ConsoleHumanActions()
        if person
        else ScriptedHumanActions(
            {
                HumanStep.APPROVE_BLUEPRINT: f"{tenant}:{approver}",
                HumanStep.SUBMIT_ENGINEERING: f"{tenant}:{operator}",
            },
            answers=inputs.discovery_answers,
        )
    )
    bundle = RunBundle.create(
        repo_root,
        inputs.run_id,
        read_tree_state(repo_root).head_sha,
        engineering_mode="DETERMINISTIC_SCAFFOLD",
        purpose="DEVELOPMENT_CHECK",
        human_actions=humans.kind,
    )
    # A short path: the scaffold tree nests deeply and Windows limits path length.
    with tempfile.TemporaryDirectory(prefix="r1", ignore_cleanup_errors=True) as scratch:
        directory = Path(scratch)
        host_log = directory / "host.log"
        # The host log is kept in the run folder also when the run stops, so a failure can be read.
        with _keeping(bundle, host_log), throwaway_postgres(directory, port=pg_port) as dsn:
            env = lab_environment(repo_root, directory, dsn=dsn, tenant_id=tenant)
            grant_principals(repo_root, env, tenant_id=tenant, workspace_id=inputs.workspace_id,
                             members=(operator, approver), approvers=(operator, approver))  # fmt: skip
            with studio_host(repo_root, env, port=port, log_path=host_log) as base_url:

                def lifecycle() -> list[dict[str, Any]]:
                    reply = httpx.get(
                        f"{base_url}{LIFECYCLE_ROUTE}",
                        params={"workspace": inputs.workspace_id, "scenario": inputs.scenario_id},
                        timeout=60,
                    )
                    reply.raise_for_status()
                    return reply.json()

                driver = StudioDriver(
                    HttpTransport(base_url),
                    workspace_id=inputs.workspace_id,
                    scenario_id=inputs.scenario_id,
                    operator_token=f"{tenant}:{operator}",
                    humans=humans,
                    lifecycle_reader=lifecycle,
                )
                doubles = httpx.get(f"{base_url}{DOUBLES_ROUTE}", timeout=60).raise_for_status().json()
                flow = driver.run_flow(inputs)
    record_flow(bundle, driver, flow)
    bundle.add_json("test_doubles.json", doubles)
    summary = dict(write(bundle, flow))
    digest = bundle.seal()
    print(json.dumps({**summary, "test_doubles": doubles, "bundle": str(bundle.directory),
                      "bundle_digest": digest}, indent=1))  # fmt: skip
    return 0


def plain_writer(bundle: RunBundle, flow: FlowResult) -> Mapping[str, Any]:
    """For a scenario with no judge of the flow records yet: they are kept, nothing is judged."""
    bundle.add_json("flow_records.json", flow.records)
    summary = {
        "notice": NOTICE,
        "stopped_at": flow.stopped_at,
        "stop_code": flow.stop_code,
        "product_business_verdict": (flow.records.get("verdict") or {}).get("overall"),
        "result": "INSUFFICIENT_EVIDENCE",
        "reason": "the reference oracles need the solution run against its fixtures, which the flow does not do",
    }
    bundle.add_json("summary.json", summary)
    return summary


def reference_flow_main(
    argv: Sequence[str] | None,
    *,
    description: str,
    runner_id: str,
    repo_root: Path,
    inputs: Callable[[str], FlowInputs],
    approver: str,
    records: Sequence[str],
    decisions: Sequence[str],
) -> int:
    """``qualify`` (agentic, refused while anything is missing) and ``baseline`` of one scenario."""
    parser = argparse.ArgumentParser(description=description)
    commands = parser.add_subparsers(dest="command", required=True)
    qualify = commands.add_parser("qualify")
    qualify.add_argument("--run-id")
    qualify.add_argument("--base-url")
    baseline = commands.add_parser("baseline")
    baseline.add_argument("--run-id", required=True)
    baseline.add_argument("--port", type=int, default=8199)
    baseline.add_argument("--pg-port", type=int, default=55433)
    baseline.add_argument("--person", action="store_true", help="ask a person for the human steps")
    args = parser.parse_args(argv)
    if args.command == "baseline":
        return drive_baseline(
            repo_root,
            inputs(args.run_id),
            approver=approver,
            port=args.port,
            pg_port=args.pg_port,
            person=args.person,
            write=plain_writer,
        )
    found = missing_preconditions(repo_root, records=records, decisions=decisions, base_url=args.base_url)
    found += [f"input --{n.replace('_', '-')}" for n in ("run_id", "base_url") if not getattr(args, n)]
    if found:
        print(json.dumps({"runner": runner_id, "status": "REFUSED", "result": "INSUFFICIENT_EVIDENCE",
                          "missing": found}, indent=1))  # fmt: skip
        return 2
    return drive_agentic(repo_root, inputs(args.run_id), base_url=args.base_url, write=plain_writer, dossier=True)
