# © Artur Czarnecki. All rights reserved.

"""CLI: ``uv run python -m scripts.qualification.ahe_w7 estimate|check|dry-run|dossier|validate|campaign``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from intergrax.contracts.evaluation_contracts import EvalDataset
from scripts.qualification.ahe_w7.authoring import validate_datasets
from scripts.qualification.ahe_w7.campaign import (
    Campaign,
    CampaignManifest,
    CampaignRefused,
    SubprocessGit,
    campaign_plan,
    preflight,
)
from scripts.qualification.ahe_w7.campaign_production import ProductionCampaignPort
from scripts.qualification.ahe_w7.dossier import build_dossier, render_markdown
from scripts.qualification.ahe_w7.dry_run import (
    PROPOSED_SAMPLE,
    synthetic_bundle,
    synthetic_datasets,
    synthetic_protocol,
)
from scripts.qualification.ahe_w7.evidence import EvidenceBundle, EvidenceRefusedError
from scripts.qualification.ahe_w7.lab_host import compose_lab_host
from scripts.qualification.ahe_w7.protocol import (
    Partition,
    Protocol,
    check_datasets,
    detection_power,
    estimate_cost,
    minimum_detectable_gain,
    required_tasks,
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_datasets(directory: Path) -> dict[Partition, EvalDataset]:
    return {
        partition: EvalDataset.model_validate_json(_read(directory / f"{partition}.json"))
        for partition in Partition
        if (directory / f"{partition}.json").is_file()
    }


def _search_datasets(directory: Path) -> dict[Partition, EvalDataset]:
    """Acquisition and search only: the holdout is not read before the searches are sealed."""
    return {
        partition: EvalDataset.model_validate_json(_read(directory / f"{partition}.json"))
        for partition in (Partition.ACQUISITION, Partition.SEARCH)
        if (directory / f"{partition}.json").is_file()
    }


def _campaign(args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parents[3]
    protocol = Protocol.model_validate_json(_read(args.protocol))
    manifest = CampaignManifest.model_validate_json(_read(args.manifest))
    datasets = _search_datasets(args.datasets)
    host, host_refusals = compose_lab_host(
        protocol, manifest, root, consent_db=args.consent_db, consent_ref=args.consent_ref
    )
    port = ProductionCampaignPort(host, host_refusals=host_refusals)
    git = SubprocessGit(root)
    if args.verb == "plan":
        refusals = preflight(protocol=protocol, manifest=manifest, datasets=datasets, git=git, port=port, root=root)
        plan = campaign_plan(protocol, manifest, experience=port.experience_consent() is not None)
        print(json.dumps({"refusals": refusals, **plan}, indent=2))
        return 1 if refusals else 0
    holdout: Path = args.holdout
    if holdout.resolve().is_relative_to(args.datasets.resolve()):
        print("REFUSED: the holdout must be kept outside the datasets directory", file=sys.stderr)
        return 1
    try:
        result = Campaign(
            protocol=protocol,
            manifest=manifest,
            datasets=datasets,
            holdout=lambda: EvalDataset.model_validate_json(_read(holdout)),
            port=port,
            git=git,
            state_dir=args.state,
            root=root,
        ).run()
    except CampaignRefused as refusal:
        for reason in refusal.reasons:
            print(f"REFUSED: {reason}", file=sys.stderr)
        return 1
    print(json.dumps({"status": result.status, "reason": result.reason, "state": str(args.state)}, indent=2))
    return 0 if result.status == "completed" else 1


def _write_dossier(
    out: Path, protocol: Protocol, datasets: dict[Partition, EvalDataset], bundle: EvidenceBundle
) -> None:
    dossier = build_dossier(protocol, datasets, bundle)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dossier.json").write_text(dossier.model_dump_json(indent=2), encoding="utf-8")
    (out / "dossier.md").write_text(render_markdown(dossier, bundle.spend), encoding="utf-8")
    print(f"dossier written to {out} (verdict {dossier.verdict}, evidence {dossier.evidence_class})")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ahe_w7")
    commands = parser.add_subparsers(dest="command", required=True)
    estimate = commands.add_parser("estimate", help="execution, token and spend estimate of the proposed sample")
    estimate.add_argument("--tokens-per-execution", type=float, default=20_000)
    estimate.add_argument("--price-per-million", type=float, default=5.0)
    estimate.add_argument("--overhead-ratio", type=float, default=0.15)
    power = commands.add_parser("power", help="detection power and required holdout tasks for the proposed gains")
    power.add_argument("--tasks", type=int, default=60)
    check = commands.add_parser("check", help="report protocol freeze gaps and dataset problems")
    check.add_argument("--protocol", type=Path, required=True)
    check.add_argument("--datasets", type=Path, required=True)
    dry = commands.add_parser("dry-run", help="synthetic offline campaign through the whole pipeline")
    dry.add_argument("--out", type=Path, default=Path(".tmp/proof/ahe-w7/dry-run"))
    dossier = commands.add_parser("dossier", help="build the dossier from supplied evidence")
    dossier.add_argument("--protocol", type=Path, required=True)
    dossier.add_argument("--datasets", type=Path, required=True)
    dossier.add_argument("--evidence", type=Path, required=True)
    dossier.add_argument("--out", type=Path, required=True)
    validate = commands.add_parser("validate", help="check authored partitions and print their content digests")
    validate.add_argument("--datasets", type=Path, required=True)
    validate.add_argument("--protocol", type=Path, default=None)
    campaign = commands.add_parser("campaign", help="plan or run the measurement campaign")
    verbs = campaign.add_subparsers(dest="verb", required=True)
    for verb in ("plan", "run"):
        item = verbs.add_parser(verb)
        item.add_argument("--protocol", type=Path, required=True)
        item.add_argument("--manifest", type=Path, required=True)
        item.add_argument("--datasets", type=Path, required=True)
        # A recorded Memory consent; without a live one the experience arm is dropped.
        item.add_argument("--consent-db", type=Path, default=None)
        item.add_argument("--consent-ref", default=None)
        if verb == "run":
            item.add_argument("--holdout", type=Path, required=True)
            item.add_argument("--state", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "estimate":
        result = estimate_cost(
            PROPOSED_SAMPLE,
            tokens_per_execution=args.tokens_per_execution,
            price_per_million_tokens=args.price_per_million,
            overhead_ratio=args.overhead_ratio,
        )
        tasks = len(PROPOSED_SAMPLE.task_classes) * PROPOSED_SAMPLE.holdout_tasks_per_class
        gains = {f"discordance_{d}": round(minimum_detectable_gain(tasks=tasks, discordance=d), 3) for d in (0.2, 0.3)}
        print(json.dumps({**result.model_dump(), "minimum_detectable_gain": gains}, indent=2))
        return 0
    if args.command == "power":
        table = {
            f"gain_{gain}": {
                f"discordance_{d}": {
                    "power": round(detection_power(tasks=args.tasks, discordance=d, gain=gain), 3),
                    "tasks_for_80_percent": required_tasks(gain=gain, discordance=d),
                }
                for d in (0.2, 0.3)
            }
            for gain in (0.05, 0.10, 0.15, 0.20)
        }
        print(json.dumps({"tasks": args.tasks, **table}, indent=2))
        return 0
    if args.command == "dry-run":
        datasets = synthetic_datasets(PROPOSED_SAMPLE)
        protocol = synthetic_protocol(datasets)
        _write_dossier(args.out, protocol, datasets, synthetic_bundle(protocol, datasets))
        return 0
    if args.command == "campaign":
        return _campaign(args)
    if args.command == "validate":
        pinned = None if args.protocol is None else Protocol.model_validate_json(_read(args.protocol))
        report = validate_datasets(_load_datasets(args.datasets), pinned)
        print(report.model_dump_json(indent=2))
        return 1 if report.problems else 0
    protocol = Protocol.model_validate_json(_read(args.protocol))
    datasets = _load_datasets(args.datasets)
    if args.command == "check":
        report = {
            "protocol_digest": protocol.digest,
            "approved": protocol.approved,
            "freeze_gaps": protocol.freeze_gaps(),
            "dataset_problems": check_datasets(protocol, datasets),
        }
        print(json.dumps(report, indent=2))
        return 1 if report["freeze_gaps"] or report["dataset_problems"] else 0
    try:
        _write_dossier(args.out, protocol, datasets, EvidenceBundle.model_validate_json(_read(args.evidence)))
    except EvidenceRefusedError as refusal:
        for problem in refusal.problems:
            print(f"REFUSED: {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
