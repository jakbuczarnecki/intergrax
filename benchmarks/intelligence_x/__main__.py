# © Artur Czarnecki. All rights reserved.

"""CLI: suite checks, ``coverage``, ``baseline-*``, ``load-run``, ``seal``, ``verify-seal``, ``log`` and tools."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from benchmarks.intelligence_x.coverage import SPECIFICATION_PATH, CoverageError, coverage_matrix, render
from benchmarks.intelligence_x.custody import CustodyAction, CustodyError, append_log, seal, verify_seal
from benchmarks.intelligence_x.harness.cli import COMMANDS as BASELINE_COMMANDS
from benchmarks.intelligence_x.harness.cli import add_commands, run_command
from benchmarks.intelligence_x.harness.load_cli import LOAD_COMMAND, add_load_command, run_load_command
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.manifest import load_manifest, manifest_path, open_manifest
from benchmarks.intelligence_x.suite import check_open_suite
from benchmarks.intelligence_x.tools_cli import COMMANDS as TOOL_COMMANDS
from benchmarks.intelligence_x.tools_cli import add_commands as add_tool_commands
from benchmarks.intelligence_x.tools_cli import run_command as run_tool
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
    coverage = commands.add_parser("coverage")
    coverage.add_argument("--evidence", type=Path, required=True)
    coverage.add_argument("--candidate", required=True)
    coverage.add_argument("--run-dir", type=Path)
    coverage.add_argument("--specification", type=Path, default=SPECIFICATION_PATH)
    coverage.add_argument("--output", type=Path, help="write the matrix as JSON")
    add_commands(commands)
    add_tool_commands(commands)
    add_load_command(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        match args.command:
            case command if command in BASELINE_COMMANDS:
                run_command(args)
            case command if command in TOOL_COMMANDS:
                return run_tool(args)
            case command if command == LOAD_COMMAND:
                run_load_command(args)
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
            case "coverage":
                matrix = coverage_matrix(
                    evidence=args.evidence,
                    candidate_sha=args.candidate,
                    specification=args.specification,
                    run_directory=args.run_dir,
                )
                if args.output is not None:
                    args.output.write_text(matrix.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
                print(render(matrix))
                return 0 if matrix.complete else 1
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
    except (CustodyError, CoverageError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
