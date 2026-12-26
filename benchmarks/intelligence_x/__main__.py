# © Artur Czarnecki. All rights reserved.

"""CLI: ``check``, ``build-manifests``, the custodian's ``seal``, ``verify-seal``, ``log``, and ``baseline-*``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from benchmarks.intelligence_x.custody import CustodyAction, CustodyError, append_log, seal, verify_seal
from benchmarks.intelligence_x.harness.cli import COMMANDS as BASELINE_COMMANDS
from benchmarks.intelligence_x.harness.cli import add_commands, run_command
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.manifest import load_manifest, manifest_path, open_manifest
from benchmarks.intelligence_x.suite import check_open_suite
from benchmarks.intelligence_x.vocabulary import OPEN_POPULATIONS, SEALED_POPULATIONS, Population


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="benchmarks.intelligence_x")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("build-manifests")
    sealing = commands.add_parser("seal")
    sealing.add_argument("--population", type=Population, choices=SEALED_POPULATIONS, required=True)
    sealing.add_argument("--tasks", type=Path, required=True)
    sealing.add_argument("--store", type=Path, required=True)
    sealing.add_argument("--public-manifest", type=Path, required=True)
    sealing.add_argument("--custodian", required=True)
    sealing.add_argument("--authority", required=True)
    sealing.add_argument("--against", type=Path, action="append", default=[])
    verifying = commands.add_parser("verify-seal")
    verifying.add_argument("--store", type=Path, required=True)
    verifying.add_argument("--public-manifest", type=Path, required=True)
    logging = commands.add_parser("log")
    logging.add_argument("--file", type=Path, required=True)
    logging.add_argument("--actor", required=True)
    logging.add_argument("--action", type=CustodyAction, choices=tuple(CustodyAction), required=True)
    logging.add_argument("--population", type=Population, choices=SEALED_POPULATIONS, required=True)
    logging.add_argument("--manifest-hash", required=True)
    logging.add_argument("--purpose", required=True)
    logging.add_argument("--authority", required=True)
    add_commands(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        match args.command:
            case command if command in BASELINE_COMMANDS:
                run_command(args)
            case "check":
                problems = check_open_suite()
                print("\n".join(problems) if problems else "no problems found")
                return 1 if problems else 0
            case "build-manifests":
                for population in OPEN_POPULATIONS:
                    manifest = open_manifest(population, load_open_population(population))
                    manifest_path(population).write_text(manifest.serialized(), encoding="utf-8", newline="\n")
            case "seal":
                manifest = seal(
                    population=args.population,
                    tasks_directory=args.tasks,
                    store=args.store,
                    public_manifest=args.public_manifest,
                    custodian=args.custodian,
                    authority=args.authority,
                    other_sealed_tasks=args.against,
                )
                print(manifest.manifest_hash)
            case "verify-seal":
                verify_seal(args.store, load_manifest(args.public_manifest))
                print("store matches manifest")
            case "log":
                entry = append_log(
                    args.file,
                    actor=args.actor,
                    action=args.action,
                    population=args.population,
                    manifest_hash=args.manifest_hash,
                    purpose=args.purpose,
                    authority=args.authority,
                )
                print(entry.entry_hash)
    except CustodyError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
