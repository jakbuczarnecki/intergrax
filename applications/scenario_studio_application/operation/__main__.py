# © Artur Czarnecki. All rights reserved.

"""Operator commands of an installation: ``python -m scenario_studio_application.operation <command>``."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv

from scenario_studio_application.operation.backup import back_up
from scenario_studio_application.operation.config import configuration_problems
from scenario_studio_application.operation.errors import OperationRefused
from scenario_studio_application.operation.ledger import export_deletions
from scenario_studio_application.operation.removal import plan_removal, remove
from scenario_studio_application.operation.restore import DeletionSource, restore
from scenario_studio_application.operation.upgrade import upgrade


def check() -> int:
    problems = configuration_problems(os.environ)
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print("configuration accepted")
    return 2 if problems else 0


def _data_dir() -> Path:
    value = os.environ.get("SCENARIO_STUDIO_DATA_DIR", "").strip()
    if not value:
        raise OperationRefused("sfx.operation.no_data_dir", "set SCENARIO_STUDIO_DATA_DIR")
    return Path(value)


def _backup(arguments: argparse.Namespace) -> None:
    workspace = os.environ.get("SCENARIO_STUDIO_WORKSPACE_ROOT", "").strip()
    report = back_up(_data_dir(), arguments.out, Path(workspace) if workspace else None)
    print(f"backup written: {report.files} files, {report.deletions} deletion proofs")
    print(f"manifest digest: {report.manifest_digest}")


def _deletions(arguments: argparse.Namespace) -> None:
    print(f"deletions written: {export_deletions(_data_dir(), arguments.out)}")


def _restore(arguments: argparse.Namespace) -> None:
    source = DeletionSource(arguments.current, arguments.deletions, arguments.confirmed_complete_by)
    report = restore(arguments.backup, arguments.into, source, arguments.workspace_into)
    print(f"restored: {report.files} files; deletions applied again: {report.deletions_applied}")
    if report.closing_to_repeat:
        print("a customer was closed after this backup: run the closing again before the host serves")


def _upgrade(_arguments: argparse.Namespace) -> None:
    before, after = upgrade(_data_dir())
    print(f"format {after}: nothing to do" if before == after else f"upgraded from format {before} to {after}")


def _remove(arguments: argparse.Namespace) -> None:
    workspace = os.environ.get("SCENARIO_STUDIO_WORKSPACE_ROOT", "").strip()
    plan = plan_removal(_data_dir(), Path(workspace) if workspace and arguments.workspace else None)
    for name in plan.removed:
        print(f"removes: {name}")
    for line in plan.stays:
        print(f"stays: {line}")
    if arguments.confirm is None:
        print(f"nothing removed; to remove, repeat with --confirm {plan.installation_id}")
        return
    remove(plan, confirm=arguments.confirm, deletions_out=arguments.deletions_out)
    print("removed")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scenario_studio_application.operation")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="check the configuration without starting the host")
    backup = commands.add_parser("backup", help="copy every store while no host runs")
    backup.add_argument("out", type=Path, help="a new or empty directory")
    backup.set_defaults(run=_backup)
    upgrading = commands.add_parser("upgrade", help="bring the data directory to the format of this program")
    upgrading.set_defaults(run=_upgrade)
    removing = commands.add_parser("remove", help="say what removal takes and what stays; remove on --confirm")
    removing.add_argument("--confirm", help="the installation id the plan prints")
    removing.add_argument("--workspace", action="store_true", help="also remove the workspace trees")
    removing.add_argument("--deletions-out", type=Path, help="where the deletions of customer data are kept")
    removing.set_defaults(run=_remove)
    deletions = commands.add_parser("deletions", help="export what was deleted for customers")
    deletions.add_argument("out", type=Path, help="the file to write")
    deletions.set_defaults(run=_deletions)
    restoring = commands.add_parser("restore", help="restore a backup into an empty directory")
    restoring.add_argument("backup", type=Path)
    restoring.add_argument("--into", type=Path, required=True, help="the new data directory")
    restoring.add_argument("--workspace-into", type=Path, help="the new workspace root")
    restoring.add_argument("--current", type=Path, help="the data directory in use until now")
    restoring.add_argument("--deletions", type=Path, help="an exported file of deletions, if that directory is lost")
    restoring.add_argument("--confirmed-complete-by", help="who states that the file holds every deletion")
    restoring.set_defaults(run=_restore)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    load_dotenv()
    if arguments.command == "check":
        return check()
    try:
        arguments.run(arguments)
    except OperationRefused as refused:
        print(f"refused {refused.code}: {refused}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
