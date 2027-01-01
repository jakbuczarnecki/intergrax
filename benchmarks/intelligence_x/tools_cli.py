# © Artur Czarnecki. All rights reserved.

"""CLI of the judging and evidence tools; none of them grants a pass or a claim by itself."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmarks.intelligence_x.custody import CustodyError
from benchmarks.intelligence_x.evidence_builder import build_evidence
from benchmarks.intelligence_x.evidence_manifest import Production, build_manifest, load_records, verify_manifest
from benchmarks.intelligence_x.harness.load_cli import LoadReport
from benchmarks.intelligence_x.harness.receipts import LedgerError
from benchmarks.intelligence_x.harness.summary import Refused, differences
from benchmarks.intelligence_x.judge import (
    claim_refusals,
    judge,
    load_rules,
    load_side,
    render,
    unmatched_conditions,
)
from benchmarks.intelligence_x.load_profiles import LoadProfileName
from benchmarks.intelligence_x.metrics import LoadFigure
from benchmarks.intelligence_x.sealed_check import check_sealed

COMMANDS = (
    "judge",
    "compare-released",
    "w9-04-claim",
    "coverage-evidence",
    "evidence-manifest",
    "contamination-check",
)


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    judging = commands.add_parser("judge")
    judging.add_argument("--baseline", type=Path, required=True, help="open run directory or released aggregate file")
    judging.add_argument("--candidate", type=Path, required=True)
    judging.add_argument("--output", type=Path, help="write the judgement as JSON")
    released = commands.add_parser("compare-released")
    released.add_argument("--baseline", type=Path, required=True)
    released.add_argument("--candidate", type=Path, required=True)
    claim = commands.add_parser("w9-04-claim")
    claim.add_argument("--candidate", type=Path, required=True)
    claim.add_argument("--baseline", type=Path)
    claim.add_argument("--claim", type=_figure, action="append", default=[], help="PROFILE:concurrency:seconds:tenants")
    claim.add_argument("--load-report", type=Path, action="append", default=[], help="load_report.json of a load-run")
    evidence = commands.add_parser("coverage-evidence")
    evidence.add_argument("--candidate", required=True)
    evidence.add_argument("--output", type=Path, required=True)
    evidence.add_argument("--run-dir", type=Path, action="append", default=[])
    evidence.add_argument("--junit", type=Path, action="append", default=[])
    evidence.add_argument("--producer")
    manifest = commands.add_parser("evidence-manifest").add_subparsers(dest="action", required=True)
    build = manifest.add_parser("build")
    build.add_argument("--folder", type=Path, required=True)
    build.add_argument("--candidate", required=True)
    build.add_argument("--producer", required=True)
    build.add_argument("--records", type=Path, help="JSON {relative path: {command, exit_code}}")
    build.add_argument("--command", dest="produced_by", help="command of the files the records do not name")
    build.add_argument("--exit-code", type=int)
    manifest.add_parser("verify").add_argument("--folder", type=Path, required=True)
    contamination = commands.add_parser("contamination-check")
    contamination.add_argument("--store", type=Path, required=True)
    contamination.add_argument("--public-manifest", type=Path, required=True)


def _figure(text: str) -> LoadFigure:
    try:
        profile, concurrency, seconds, tenants = text.split(":")
        return LoadFigure(LoadProfileName(profile), int(concurrency), int(seconds), int(tenants))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected PROFILE:concurrency:seconds:tenants") from exc


def _judge(args: argparse.Namespace) -> int:
    judgement = judge(load_rules(), load_side(args.baseline), load_side(args.candidate))
    if args.output is not None:
        args.output.write_text(judgement.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    print(render(judgement))
    return 0 if judgement.overall.value == "pass" else 1


def _compare_released(args: argparse.Namespace) -> int:
    if args.baseline.is_dir() or args.candidate.is_dir():
        raise Refused("compare-released reads aggregate files; run directories belong to baseline-compare")
    baseline, candidate = load_side(args.baseline), load_side(args.candidate)
    unmatched = unmatched_conditions(baseline, candidate)
    if unmatched:
        raise Refused("unmatched: " + "; ".join(unmatched))
    print(differences(baseline.report, candidate.report).model_dump_json(indent=2))
    return 0


def _claim(args: argparse.Namespace) -> int:
    loads = [LoadReport.model_validate_json(path.read_bytes()) for path in args.load_report]
    baseline = None if args.baseline is None else load_side(args.baseline)
    refusals = claim_refusals(load_side(args.candidate), baseline, args.claim, loads)
    print("\n".join(refusals) if refusals else "nothing here refuses the claim; this grants no pass")
    return 1 if refusals else 0


def _manifest(args: argparse.Namespace) -> int:
    if args.action == "verify":
        problems = verify_manifest(args.folder)
        print("\n".join(problems) if problems else "folder matches its manifest")
        return 1 if problems else 0
    if (args.produced_by is None) != (args.exit_code is None):
        raise Refused("--command and --exit-code are given together")
    default = None if args.produced_by is None else Production(command=args.produced_by, exit_code=args.exit_code)
    built = build_manifest(
        folder=args.folder,
        candidate_sha=args.candidate,
        producer=args.producer,
        records={} if args.records is None else load_records(args.records, args.folder),
        default=default,
    )
    print(f"{len(built.artifacts)} artifacts; {built.digest}")
    return 0


def run_command(args: argparse.Namespace) -> int:
    """Raise ``CustodyError`` for every refusal, so the suite CLI reports it once."""
    try:
        match args.command:
            case "judge":
                return _judge(args)
            case "compare-released":
                return _compare_released(args)
            case "w9-04-claim":
                return _claim(args)
            case "coverage-evidence":
                built = build_evidence(
                    output=args.output,
                    candidate_sha=args.candidate,
                    run_directories=args.run_dir,
                    junit_files=args.junit,
                    producer=args.producer,
                )
                print(f"{len(built.entries)} entries; reviewer is left to the independent review")
            case "evidence-manifest":
                return _manifest(args)
            case "contamination-check":
                result = check_sealed(args.store, args.public_manifest)
                print(result.model_dump_json(indent=2))
                return 0 if result.clean else 1
    except (LedgerError, Refused) as exc:
        raise CustodyError(str(exc)) from exc
    except (OSError, ValueError) as exc:
        # Validation messages quote their input, which may be sealed content.
        raise CustodyError(f"invalid input ({type(exc).__name__})") from exc
    return 0
