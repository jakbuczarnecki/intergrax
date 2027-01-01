# © Artur Czarnecki. All rights reserved.

"""CLI: ``load-run``, one load profile in this process over an open population."""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path

from benchmarks.intelligence_x.custody import CustodyError
from benchmarks.intelligence_x.grading import TrialContext
from benchmarks.intelligence_x.harness.load import (
    LoadResult,
    build_result,
    measure_telemetry_overhead,
    run_load,
)
from benchmarks.intelligence_x.harness.profile import (
    Environment,
    RunProfile,
    RunRefused,
    build_profile,
    collect_environment,
)
from benchmarks.intelligence_x.harness.receipts import SystemUnderTest
from benchmarks.intelligence_x.harness.runtime import AdmittedRuntimeTrialRunner
from benchmarks.intelligence_x.harness.target import TargetTrialRunner
from benchmarks.intelligence_x.load_profiles import PROPOSED_LOAD_PROFILES, LoadProfileName
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.manifest import load_manifest, manifest_path, open_manifest
from benchmarks.intelligence_x.schema import StrictModel
from benchmarks.intelligence_x.vocabulary import OPEN_POPULATIONS, Population

LOAD_COMMAND = "load-run"
REPORT_FILE = "load_report.json"
GOALS_FILE = "goals.jsonl"


class LoadReport(StrictModel):
    run_id: str
    system: SystemUnderTest
    population: Population
    manifest_hash: str
    profile: RunProfile
    environment: Environment
    thresholds_ref: str | None
    result: LoadResult


def add_load_command(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    load = commands.add_parser(LOAD_COMMAND)
    load.add_argument("--load-profile", type=LoadProfileName, choices=tuple(LoadProfileName), required=True)
    load.add_argument("--population", type=Population, choices=OPEN_POPULATIONS, required=True)
    load.add_argument("--run-dir", type=Path, required=True)
    load.add_argument("--profile-id", required=True)
    load.add_argument("--arrivals-per-second", type=float, required=True, help="rate at base concurrency")
    load.add_argument("--scale", type=float, default=1.0, help="share of the duration; below 1 supports no claim")
    load.add_argument("--telemetry-pairs", type=int, default=0)
    load.add_argument("--system", type=SystemUnderTest, choices=tuple(SystemUnderTest), default=SystemUnderTest.TARGET)
    load.add_argument("--temperature", type=float, default=0.0)
    load.add_argument("--max-output-tokens", type=int, default=2_000)
    load.add_argument("--live", action="store_true")
    load.add_argument("--authority")
    load.add_argument("--provider")
    load.add_argument("--model")
    load.add_argument("--thresholds-ref")


def _run(args: argparse.Namespace) -> None:
    thresholds_ref: str | None = (args.thresholds_ref or "").strip() or None
    if args.system is SystemUnderTest.TARGET and args.live and thresholds_ref is None:
        raise RunRefused("a live target run needs --thresholds-ref: thresholds are locked before any candidate result")
    profile = build_profile(
        profile_id=args.profile_id,
        live=args.live,
        authority=args.authority,
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        trials_per_task=None,
    )
    environment = collect_environment()
    tasks = load_open_population(args.population)
    committed = load_manifest(manifest_path(args.population))
    if committed.manifest_hash != open_manifest(args.population, tasks).manifest_hash:
        raise RunRefused("the tasks differ from the committed manifest")
    directory: Path = args.run_dir
    if directory.exists() and any(directory.iterdir()):
        raise RunRefused("a load run needs an empty run directory")
    load_profile = next(p for p in PROPOSED_LOAD_PROFILES if p.name is args.load_profile)
    run_id = uuid.uuid4().hex
    context = TrialContext(
        trial_id=run_id[:8],
        trial_index=0,
        population=args.population,
        manifest_hash=committed.manifest_hash,
        code_sha=environment.code_sha,
        environment={"profile_id": profile.profile_id, "load_profile": load_profile.name.value},
    )
    runner_type = TargetTrialRunner if args.system is SystemUnderTest.TARGET else AdmittedRuntimeTrialRunner
    runner = runner_type(profile=profile, work_directory=directory)
    outcome = run_load(
        load_profile,
        tasks,
        runner,
        context,
        arrivals_per_second=args.arrivals_per_second,
        scale=args.scale,
    )
    telemetry = None
    if args.telemetry_pairs:
        telemetry = measure_telemetry_overhead(
            runner,
            runner_type(profile=profile, work_directory=directory, durable_telemetry=False),
            tasks,
            context,
            pairs=args.telemetry_pairs,
        )
    result = build_result(
        load_profile,
        outcome,
        arrivals_per_second=args.arrivals_per_second,
        scale=args.scale,
        live=profile.live,
        telemetry=telemetry,
    )
    report = LoadReport(
        run_id=run_id,
        system=args.system,
        population=args.population,
        manifest_hash=committed.manifest_hash,
        profile=profile,
        environment=environment,
        thresholds_ref=thresholds_ref,
        result=result,
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / GOALS_FILE).write_text(
        "".join(row.model_dump_json() + "\n" for row in outcome.rows), encoding="utf-8", newline="\n"
    )
    (directory / REPORT_FILE).write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"load run {run_id} ({result.topology}): offered {result.offered}, shed {result.shed}, "
        f"finished {result.finished}, claim refusals {len(result.claim_refusals)}"
    )


def run_load_command(args: argparse.Namespace) -> None:
    """Raise ``CustodyError`` for every refusal, so the suite CLI reports it once."""
    try:
        _run(args)
    except RunRefused as exc:
        raise CustodyError(str(exc)) from exc
    except ValueError as exc:
        raise CustodyError(f"invalid input ({type(exc).__name__})") from exc
