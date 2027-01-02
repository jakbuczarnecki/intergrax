# © Artur Czarnecki. All rights reserved.

"""Recovery steps of the runbook: missed starts, the schedule, a new start, a jumped clock, anomalies."""

from __future__ import annotations

import argparse
from pathlib import Path

from agents.scenario_factory.deployment import (
    AdmissionGate,
    DeploymentStarter,
    StartLedger,
    SuspensionBoard,
)
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue
from ops_common import Stores, clock, open_stores, parser, person, run
from ops_deployment import DecisionFile


def starter(stores: Stores, decisions: Path) -> DeploymentStarter:
    return DeploymentStarter(
        records=stores.records,
        gate=AdmissionGate(source=DecisionFile(decisions), test_tenant_id=stores.scope.tenant_id),
        ledger=StartLedger(stores.documents),
        queue=DocumentStoreTaskQueue(stores.documents),
        board=SuspensionBoard(stores.documents),
        clock=clock,
    )


def reconcile(stores: Stores, arguments: argparse.Namespace) -> None:
    sent = None
    if arguments.sent is not None:
        sent = [line.strip() for line in arguments.sent.read_text("utf-8").splitlines() if line.strip()]
    result = starter(stores, arguments.decisions).reconcile(
        stores.scope, arguments.scenario, arguments.deployment, sent_by_source=sent
    )
    print(f"source_coverage={result.source_coverage}")
    print(f"missed={list(result.missed)}")


def tick(stores: Stores, arguments: argparse.Namespace) -> None:
    result = starter(stores, arguments.decisions).tick(stores.scope, arguments.scenario, arguments.deployment)
    print(f"clock_went_back={result.clock_went_back} complete={result.complete}")
    print(f"started={[item.key for item in result.started]}")
    print(f"missed={len(result.missed)}")
    for key in result.missed:
        print(f"  missed {key}")
    print(f"refused={list(result.refused)}")


def start(stores: Stores, arguments: argparse.Namespace) -> None:
    outcome = starter(stores, arguments.decisions).person(
        stores.scope,
        arguments.scenario,
        arguments.deployment,
        request_id=arguments.request,
        requested_by=person(arguments.person),
    )
    print(f"{outcome.status} {outcome.key}")


def accept_clock(stores: Stores, arguments: argparse.Namespace) -> None:
    starter(stores, arguments.decisions).accept_clock(
        stores.scope, arguments.scenario, arguments.deployment, accepted_by=person(arguments.person)
    )
    print("CLOCK_ACCEPTED")


def anomalies(stores: Stores, arguments: argparse.Namespace) -> None:
    rows = starter(stores, arguments.decisions).anomalies(stores.scope, arguments.scenario, arguments.deployment)
    print(f"{len(rows)} anomalies")
    for row in sorted(rows, key=lambda item: (str(item["kind"]), str(item.get("key")))):
        print(f"{row['kind']} {row.get('key')} {row.get('detail')}")


def main() -> None:
    top = parser(__doc__ or "")
    commands = top.add_subparsers(required=True)
    for name, action in (
        ("reconcile", reconcile),
        ("tick", tick),
        ("start", start),
        ("accept-clock", accept_clock),
        ("anomalies", anomalies),
    ):
        command = commands.add_parser(name)
        command.set_defaults(action=action)
        command.add_argument("--scenario", required=True)
        command.add_argument("--deployment", required=True)
        command.add_argument("--decisions", required=True, type=Path)
        if action is reconcile:
            command.add_argument("--sent", type=Path, default=None)
        if action in (accept_clock, start):
            command.add_argument("--person", required=True)
        if action is start:
            command.add_argument("--request", required=True)
    arguments = top.parse_args()
    with open_stores(arguments) as stores:
        arguments.action(stores, arguments)


if __name__ == "__main__":
    run(main)
