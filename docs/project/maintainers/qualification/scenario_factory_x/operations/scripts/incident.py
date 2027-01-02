# © Artur Czarnecki. All rights reserved.

"""Incident steps of the runbook: status, alerts, suspend, keep evidence, show, roll back, resume."""

from __future__ import annotations

import argparse
from pathlib import Path

from agents.scenario_factory.deployment import DeploymentRefused, IncidentEvidence, IncidentRecord, SuspensionBoard
from agents.scenario_factory.deployment.journal import RunRef
from agents.scenario_factory.deployment.partitions import suspension_partition
from agents.scenario_factory.monitoring import ProductionAlert
from agents.scenario_factory.persistence.scope import INCIDENT_RECORD_KIND, PRODUCTION_ALERT_KIND, SfxScope
from intergrax.contracts.validation import compute_sha256_content_digest
from ops_common import Stores, open_stores, parser, person, run
from ops_deployment import deployment_service, deployments, incident_service, kind_ids


def journal_lines(board: SuspensionBoard, scope: SfxScope, scenario_id: str, deployment_id: str) -> None:
    partition = suspension_partition(scope, scenario_id)
    runs = board.journal.run_rows(partition)
    for row in runs.values():
        if row["deployment_id"] != deployment_id:
            continue
        print(f"  run {row['start']} {row['state']}")
        if row.get("admission"):
            print(f"    portfolio admission {row['admission']} {row.get('admission_code') or ''}".rstrip())
    for key, row in board.journal.accepted_rows(partition).items():
        if row["deployment_id"] != deployment_id or key.replace("accepted:", "run:", 1) in runs:
            continue
        try:
            active = board.require_active(scope, scenario_id, deployment_id)
        except DeploymentRefused:
            active = None
        accepted = board.journal.accepted_epoch(RunRef(scope, scenario_id, deployment_id, str(row["start"])))
        stale = "" if accepted == active else "  STALE: admitted before a suspension, a worker refuses it"
        print(f"  queued start {row['start']}{stale}")
    for ticket, row in board.journal.write_rows(partition).items():
        print(f"  write {ticket} {row['state']}")


def status(stores: Stores, arguments: argparse.Namespace) -> None:
    board = SuspensionBoard(stores.documents)
    found = deployments(stores)
    if not found:
        print("no deployment in this tenant and workspace")
    for record in found:
        try:
            board.require_active(stores.scope, record.scenario_id, record.deployment_id)
            state = "ACTIVE"
        except DeploymentRefused as refusal:
            state = str(refusal)
        print(f"scenario={record.scenario_id} deployment={record.deployment_id} record_version={record.version}")
        print(f"  package {record.package.package_id} {record.package.package_version}  {record.environment_class}")
        print(f"  admission {record.admission.decision_id} {record.admission.kind} until {record.admission.expires_at}")
        print(f"  rollback target {record.rollback.package.package_version} ({record.rollback.decision_id})")
        print(f"  state {state}")
        journal_lines(board, stores.scope, record.scenario_id, record.deployment_id)
    for artifact_id in kind_ids(stores, INCIDENT_RECORD_KIND):
        incident = stores.records.current(stores.scope, artifact_id, IncidentRecord)
        if incident is not None:
            resumed = "resumed" if incident.resumption else "open"
            print(f"incident {incident.incident_id} {incident.deployment_id} {incident.cause_code} {resumed}")


def alerts(stores: Stores, arguments: argparse.Namespace) -> None:
    ids = kind_ids(stores, PRODUCTION_ALERT_KIND)
    if not ids:
        print("no alert record; this does not prove that the scenario is healthy")
    for artifact_id in ids:
        alert = stores.records.current(stores.scope, artifact_id, ProductionAlert)
        if alert is not None:
            print(f"{alert.created_at} {alert.scenario_id}/{alert.deployment_id} {alert.subject} {alert.cause}")


def suspend(stores: Stores, arguments: argparse.Namespace) -> None:
    record = incident_service(stores).suspend(
        stores.scope,
        arguments.scenario,
        arguments.deployment,
        cause_code=arguments.cause,
        suspended_by=person(arguments.person),
    )
    print(f"SUSPENDED incident={record.incident_id} version={record.version}")
    print(f"confirmed_after_ms={record.confirmed_after_ms} limit_ms={record.limit_ms}")
    print(f"runs={[(item.run_key, item.state) for item in record.runs]}")
    print(f"writes={[(item.attempt_id, item.state) for item in record.writes]}")


def keep(stores: Stores, arguments: argparse.Namespace) -> None:
    source: Path = arguments.file
    into: Path = arguments.into
    into.mkdir(parents=True, exist_ok=True)
    body = source.read_bytes()
    evidence_id = arguments.id or source.name
    digest = compute_sha256_content_digest(body)
    target = into / f"{digest[7:19]}-{source.name}"
    record = incident_service(stores).assess(
        stores.scope,
        arguments.scenario,
        arguments.incident,
        assessed_by=person(arguments.person),
        evidence=(IncidentEvidence(evidence_id=evidence_id, digest=digest),),
    )
    target.write_bytes(body)
    print(f"KEPT {target}\nincident={record.incident_id} version={record.version} {evidence_id} {digest}")


def show(stores: Stores, arguments: argparse.Namespace) -> None:
    record = incident_service(stores).current(stores.scope, arguments.scenario, arguments.incident)
    print(record.model_dump_json(indent=2))


def roll_back(stores: Stores, arguments: argparse.Namespace) -> None:
    service = deployment_service(
        stores,
        decisions=arguments.decisions,
        packages=arguments.packages,
        builder=arguments.builder,
        runtime_root=arguments.runtime_root,
    )
    record, composed = service.roll_back(
        stores.scope, arguments.scenario, arguments.deployment, rolled_back_by=person(arguments.person)
    )
    composed.runtime.close()
    print(f"ROLLED_BACK record_version={record.version} now={record.package.package_version}")
    print(f"new rollback target={record.rollback.package.package_version}; the deployment is still suspended")


def resume(stores: Stores, arguments: argparse.Namespace) -> None:
    record = incident_service(stores).resume(
        stores.scope,
        arguments.scenario,
        arguments.deployment,
        resumed_by=person(arguments.person),
        reason_code=arguments.reason,
    )
    print(f"RESUMED incident={record.incident_id} version={record.version}")


def main() -> None:
    top = parser(__doc__ or "")
    commands = top.add_subparsers(required=True)
    for name, action, options in (
        ("status", status, ()),
        ("alerts", alerts, ()),
        ("suspend", suspend, ("scenario", "deployment", "cause", "person")),
        ("keep", keep, ("scenario", "incident", "person")),
        ("show", show, ("scenario", "incident")),
        ("rollback", roll_back, ("scenario", "deployment", "person", "builder")),
        ("resume", resume, ("scenario", "deployment", "person", "reason")),
    ):
        command = commands.add_parser(name)
        command.set_defaults(action=action)
        for option in options:
            command.add_argument(f"--{option}", required=True)
        if action is keep:
            command.add_argument("--file", required=True, type=Path)
            command.add_argument("--into", required=True, type=Path)
            command.add_argument("--id", default=None)
        if action is roll_back:
            for option in ("decisions", "packages", "runtime-root"):
                command.add_argument(f"--{option}", required=True, type=Path)
    arguments = top.parse_args()
    with open_stores(arguments) as stores:
        arguments.action(stores, arguments)


if __name__ == "__main__":
    run(main)
