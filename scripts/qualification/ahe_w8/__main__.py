# © Artur Czarnecki. All rights reserved.

"""CLI: ``uv run python -m scripts.qualification.ahe_w8 scenario|scenario-run|scenario-approve|benefit|audit|verify``.

``scenario-run`` calls the pinned model; a hosted provider reads its API key from the environment.
A local model (``--provider ollama``) needs no key: it is pinned by content digest and selects its
notional price table with ``--price-table`` and ``--price-table-digest``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from intergrax.contracts.evaluation_contracts import EvalDataset, EvalRun
from intergrax.runtime.execution.budget.owner_accounting_factory import (
    PRODUCT_PRICE_TABLE_DIGEST,
    PRODUCT_PRICE_TABLE_PATH,
)
from scripts.qualification.ahe_w7.campaign import SubprocessGit
from scripts.qualification.ahe_w7.lab_host import (
    LabHostSettings,
    compose_measured_lab_host,
    model_host_refusals,
)
from scripts.qualification.ahe_w7.protocol import ModelSettings
from scripts.qualification.ahe_w8.audit_package import AuditPackage, build_audit_package, verify_audit_package
from scripts.qualification.ahe_w8.reference_scenario import (
    TENANT,
    measure_adaptive_benefit,
    run_reference_scenario,
)
from scripts.qualification.ahe_w8.scenario_runner import (
    DEFAULT_TOKEN_CEILING,
    SCENARIO_MIN_GOLDEN_PASS_RATE,
    ScenarioRefused,
    ScenarioRunSettings,
    approve_promotion,
    run_scenario,
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ahe_w8")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("scenario", help="run the synthetic reference scenario")
    run = commands.add_parser("scenario-run", help="run the reference scenario on the pinned model")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--seed", type=int, required=True)
    for name in ("--code-sha", "--model", "--model-revision", "--consent-ref"):
        run.add_argument(name, required=True)
    run.add_argument(
        "--max-spend", type=float, required=True, help="spend cap of the run in the price table's units; no default"
    )
    run.add_argument("--consent-db", type=Path, required=True)
    run.add_argument("--provider", default="openai")
    run.add_argument("--price-table", type=Path, default=PRODUCT_PRICE_TABLE_PATH)
    run.add_argument("--price-table-digest", default=PRODUCT_PRICE_TABLE_DIGEST)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--max-output-tokens", type=int, default=512)
    run.add_argument("--token-ceiling", type=int, default=DEFAULT_TOKEN_CEILING)
    run.add_argument("--max-hours", type=float, default=4.0)
    run.add_argument("--repo", type=Path, default=Path("."))
    approve = commands.add_parser("scenario-approve", help="approve the promotion proposal of a run")
    approve.add_argument("--out", type=Path, required=True)
    approve.add_argument("--approver-id", required=True)
    benefit = commands.add_parser("benefit", help="compare two paired canonical eval runs")
    for name in ("--dataset", "--baseline", "--adaptive"):
        benefit.add_argument(name, type=Path, required=True)
    audit = commands.add_parser("audit", help="build the audit package of one commit")
    audit.add_argument("--revision", required=True)
    audit.add_argument("--out", type=Path, required=True)
    verify = commands.add_parser("verify", help="check an audit package against git")
    verify.add_argument("--package", type=Path, required=True)
    for command in (audit, verify):
        command.add_argument("--repo", type=Path, default=Path("."))
    return parser


def _run_scenario(args: argparse.Namespace) -> int:
    git = SubprocessGit(args.repo)
    reasons = []
    if git.head() != args.code_sha:
        reasons.append("--code-sha is not the checked out commit")
    if not git.is_clean():
        reasons.append("the worktree has uncommitted changes")
    model = ModelSettings(
        model_id=args.model,
        revision=args.model_revision,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
    )
    reasons.extend(
        model_host_refusals(
            model,
            code_sha=args.code_sha,
            provider=args.provider,
            price_table=args.price_table,
            price_table_digest=args.price_table_digest,
        )
    )
    if reasons:
        raise ScenarioRefused(reasons)
    host, refusals = compose_measured_lab_host(
        LabHostSettings(
            tenant_id=TENANT,
            code_sha=args.code_sha,
            provider=args.provider,
            model=model,
            price_table=args.price_table,
            price_table_digest=args.price_table_digest,
            min_golden_pass_rate=SCENARIO_MIN_GOLDEN_PASS_RATE,
        ),
        consent_db=args.consent_db,
        consent_ref=args.consent_ref,
    )
    if host is None:
        raise ScenarioRefused(refusals)
    settings = ScenarioRunSettings(
        out=args.out,
        seed=args.seed,
        code_sha=args.code_sha,
        max_spend=args.max_spend,
        provider=args.provider,
        model=model,
        price_table=args.price_table,
        price_table_digest=args.price_table_digest,
        token_ceiling=args.token_ceiling,
        max_hours=args.max_hours,
    )
    report = run_scenario(settings, host)
    print(report.model_dump_json(indent=2))
    return 1 if report.halt_reason else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "scenario":
        print(run_reference_scenario().model_dump_json(indent=2))
        return 0
    if args.command in ("scenario-run", "scenario-approve"):
        try:
            if args.command == "scenario-run":
                return _run_scenario(args)
            print(approve_promotion(args.out, args.approver_id).model_dump_json(indent=2))
            return 0
        except ScenarioRefused as refused:
            for reason in refused.reasons:
                print(reason)
            return 2
    if args.command == "benefit":
        report = measure_adaptive_benefit(
            EvalDataset.model_validate_json(_read(args.dataset)),
            EvalRun.model_validate_json(_read(args.baseline)),
            EvalRun.model_validate_json(_read(args.adaptive)),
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
