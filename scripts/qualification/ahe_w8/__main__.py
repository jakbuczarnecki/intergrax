# © Artur Czarnecki. All rights reserved.

"""CLI: ``uv run python -m scripts.qualification.ahe_w8 scenario|benefit|audit|verify``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from intergrax.contracts.evaluation_contracts import EvalDataset, EvalRun
from intergrax.runtime.adaptive.agent_design_search.consumer_contracts import ConsumerEvidenceClass
from scripts.qualification.ahe_w8.audit_package import AuditPackage, build_audit_package, verify_audit_package
from scripts.qualification.ahe_w8.reference_scenario import measure_adaptive_benefit, run_reference_scenario


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ahe_w8")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("scenario", help="run the synthetic reference scenario")
    benefit = commands.add_parser("benefit", help="measure benefit from two canonical eval runs")
    for name in ("--dataset", "--baseline", "--adaptive"):
        benefit.add_argument(name, type=Path, required=True)
    benefit.add_argument("--evidence-class", type=ConsumerEvidenceClass, required=True)
    audit = commands.add_parser("audit", help="build the audit package of one commit")
    audit.add_argument("--revision", required=True)
    audit.add_argument("--out", type=Path, required=True)
    verify = commands.add_parser("verify", help="check an audit package against git")
    verify.add_argument("--package", type=Path, required=True)
    for command in (audit, verify):
        command.add_argument("--repo", type=Path, default=Path("."))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "scenario":
        print(run_reference_scenario().model_dump_json(indent=2))
        return 0
    if args.command == "benefit":
        report = measure_adaptive_benefit(
            EvalDataset.model_validate_json(_read(args.dataset)),
            EvalRun.model_validate_json(_read(args.baseline)),
            EvalRun.model_validate_json(_read(args.adaptive)),
            evidence_class=args.evidence_class,
        )
        print(report.model_dump_json(indent=2))
        return 0
    if args.command == "audit":
        package = build_audit_package(args.repo, args.revision)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(package.model_dump_json(indent=2), encoding="utf-8")
        print(f"{len(package.files)} files at {package.commit_sha}; digest {package.digest}")
        print(f"packages without recorded acceptance: {len(package.not_accepted)} of {len(package.packages)}")
        return 0
    problems = verify_audit_package(args.repo, AuditPackage.model_validate_json(_read(args.package)))
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
