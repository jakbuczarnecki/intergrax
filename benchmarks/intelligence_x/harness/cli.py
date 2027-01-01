# © Artur Czarnecki. All rights reserved.

"""CLI: ``baseline-run``, ``baseline-summary``, ``baseline-release``, ``baseline-compare``."""

from __future__ import annotations

import argparse
import contextlib
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from benchmarks.intelligence_x.custody import CustodyAction, CustodyError, append_log, require_outside_git, verify_seal
from benchmarks.intelligence_x.grading import TrialContext
from benchmarks.intelligence_x.harness.product import open_product, require_imported_from
from benchmarks.intelligence_x.harness.profile import (
    REPOSITORY_ROOT,
    Environment,
    RunProfile,
    RunRefused,
    build_profile,
    collect_environment,
)
from benchmarks.intelligence_x.harness.receipts import (
    Ledger,
    LedgerError,
    PlannedTrial,
    RunPlan,
    SystemUnderTest,
    load_run,
)
from benchmarks.intelligence_x.harness.runtime import AdmittedRuntimeTrialRunner
from benchmarks.intelligence_x.harness.summary import Refused, compare, open_report, sealed_release
from benchmarks.intelligence_x.loader import load_open_population, load_task_directory
from benchmarks.intelligence_x.manifest import load_manifest, manifest_path, open_manifest
from benchmarks.intelligence_x.schema import TaskSpec
from benchmarks.intelligence_x.vocabulary import OPEN_POPULATIONS, SEALED_POPULATIONS, Population

COMMANDS = ("baseline-run", "baseline-summary", "baseline-release", "baseline-compare")


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    run = commands.add_parser("baseline-run")
    run.add_argument("--population", type=Population, choices=tuple(Population), required=True)
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--profile-id", required=True)
    run.add_argument("--trials", type=int)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--max-output-tokens", type=int, default=2_000)
    run.add_argument("--live", action="store_true")
    run.add_argument("--authority")
    run.add_argument("--provider")
    run.add_argument("--model")
    run.add_argument("--system", type=SystemUnderTest, choices=tuple(SystemUnderTest), default=SystemUnderTest.BASELINE)
    run.add_argument("--thresholds-ref")
    run.add_argument("--product-root", type=Path, help="measure this checkout; start through product_run")
    summary = commands.add_parser("baseline-summary")
    summary.add_argument("--run-dir", type=Path, required=True)
    release = commands.add_parser("baseline-release")
    release.add_argument("--run-dir", type=Path, required=True)
    comparing = commands.add_parser("baseline-compare")
    comparing.add_argument("--baseline", type=Path, required=True)
    comparing.add_argument("--candidate", type=Path, required=True)
    for parser in (run, release):
        parser.add_argument("--store", type=Path)
        parser.add_argument("--public-manifest", type=Path)
        parser.add_argument("--actor")
        parser.add_argument("--custody-authority")


def _sealed_tasks(args: argparse.Namespace) -> tuple[tuple[TaskSpec, ...], str]:
    if not (args.store and args.public_manifest and args.actor and args.custody_authority):
        raise RunRefused("a sealed population needs --store, --public-manifest, --actor and --custody-authority")
    store = require_outside_git(args.store)
    if not args.run_dir.resolve().is_relative_to(store):
        raise RunRefused("raw records of a sealed population stay inside its store")
    manifest = load_manifest(args.public_manifest)
    verify_seal(store, manifest)
    return load_task_directory(store / "tasks"), manifest.manifest_hash


def _log(
    args: argparse.Namespace,
    action: CustodyAction,
    population: Population,
    manifest_hash: str,
    purpose: str = "IIS-W1-06 baseline",
) -> None:
    append_log(
        args.store / "reveal_log.jsonl",
        actor=args.actor,
        action=action,
        population=population,
        manifest_hash=manifest_hash,
        purpose=purpose,
        authority=args.custody_authority,
    )


def _open_tasks(population: Population) -> tuple[tuple[TaskSpec, ...], str]:
    tasks = load_open_population(population)
    committed = load_manifest(manifest_path(population))
    if committed.manifest_hash != open_manifest(population, tasks).manifest_hash:
        raise RunRefused("the tasks differ from the committed manifest")
    return tasks, committed.manifest_hash


def _plan(
    population: Population,
    manifest_hash: str,
    tasks: Sequence[TaskSpec],
    profile: RunProfile,
    environment: Environment,
    system: SystemUnderTest = SystemUnderTest.BASELINE,
    thresholds_ref: str | None = None,
) -> RunPlan:
    run_id = uuid.uuid4().hex
    return RunPlan(
        run_id=run_id,
        population=population,
        manifest_hash=manifest_hash,
        profile=profile,
        environment=environment,
        system=system,
        thresholds_ref=thresholds_ref,
        trials=tuple(
            PlannedTrial(
                trial_id=f"{run_id[:8]}-{number:04d}-{index}",
                trial_index=index,
                family=task.family,
                task_id=task.task_id,
                task_version=task.version,
                task_content_hash=task.content_hash,
                seed=task.seed,
                limits=task.limits,
            )
            for number, task in enumerate(tasks)
            for index in range(profile.trials_per_task)
        ),
    )


def _runner_type(system: SystemUnderTest) -> type[AdmittedRuntimeTrialRunner]:
    """The goal path is imported only for the target; a product without it cannot be a target."""
    if system is SystemUnderTest.BASELINE:
        return AdmittedRuntimeTrialRunner
    try:
        from benchmarks.intelligence_x.harness.target import TargetTrialRunner
    except ImportError as exc:
        raise RunRefused(f"the target profile needs goal support, which this product lacks: {exc}") from exc
    return TargetTrialRunner


def execute_plan(
    plan: RunPlan, tasks: Mapping[str, TaskSpec], directory: Path, guard: Callable[[], None] | None = None
) -> None:
    """Every planned trial is announced before it runs; an interrupted run stays incomplete."""
    ledger = Ledger.create(directory, plan)
    runner = _runner_type(plan.system)(profile=plan.profile, work_directory=directory)
    for planned in plan.trials:
        context = TrialContext(
            trial_id=planned.trial_id,
            trial_index=planned.trial_index,
            population=plan.population,
            manifest_hash=plan.manifest_hash,
            code_sha=plan.environment.code_sha,
            environment={
                "profile_id": plan.profile.profile_id,
                "provider": plan.profile.provider,
                "model": plan.profile.model,
                "lock_sha256": plan.environment.lock_sha256,
                "python": plan.environment.python_version,
                "platform": plan.environment.platform,
                **({} if plan.environment.harness_sha is None else {"harness_sha": plan.environment.harness_sha}),
            },
        )
        ledger.append("started", planned.trial_id)
        receipt = runner.run_trial_with_receipt(tasks[planned.task_id], context)
        if guard is not None:
            guard()
        ledger.append("finished", planned.trial_id, receipt)


def _run(args: argparse.Namespace) -> None:
    if args.system is SystemUnderTest.TARGET and args.live and not (args.thresholds_ref or "").strip():
        raise RunRefused("a live target run needs --thresholds-ref: thresholds are locked before any candidate result")
    profile = build_profile(
        profile_id=args.profile_id,
        live=args.live,
        authority=args.authority,
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        trials_per_task=args.trials,
    )
    if args.product_root is None:
        require_imported_from(REPOSITORY_ROOT)
        product, environment = None, collect_environment()
    else:
        product = open_product(args.product_root)
        environment = product.environment
    # Refuse an unusable system before anything is logged or recorded.
    _runner_type(args.system)
    sealed = args.population in SEALED_POPULATIONS
    tasks, manifest_hash = _sealed_tasks(args) if sealed else _open_tasks(args.population)
    plan = _plan(args.population, manifest_hash, tasks, profile, environment, args.system, args.thresholds_ref)
    if sealed:
        purpose = "IIS-W1-06 baseline" if args.system is SystemUnderTest.BASELINE else "IIS-W9-02 target run"
        _log(args, CustodyAction.ACCESSED, args.population, manifest_hash, purpose)
        if args.system is SystemUnderTest.BASELINE:
            _log(args, CustodyAction.BASELINE_RUN, args.population, manifest_hash, purpose)
    directory = args.run_dir.resolve()
    # A product that reads relative to the working directory reads its own checkout.
    with contextlib.chdir(Path.cwd() if product is None else product.root):
        execute_plan(plan, {t.task_id: t for t in tasks}, directory, None if product is None else product.verify)
    print(f"run {plan.run_id}: {len(plan.trials)} planned trials recorded; plan {plan.plan_hash}")


def _report_of_open_run(directory: Path) -> tuple[RunPlan, str]:
    plan, receipts = load_run(directory)
    if plan.population not in OPEN_POPULATIONS:
        raise RunRefused("a sealed population is only released with baseline-release")
    tasks = {t.task_id: t for t in load_open_population(plan.population)}
    return plan, open_report(plan, receipts, tasks).model_dump_json(indent=2)


def _release(args: argparse.Namespace) -> None:
    plan, receipts = load_run(args.run_dir)
    tasks, manifest_hash = _sealed_tasks(args)
    if manifest_hash != plan.manifest_hash:
        raise RunRefused("the store does not hold the population of this run")
    report = sealed_release(plan, receipts, {t.task_id: t for t in tasks})
    _log(args, CustodyAction.AGGREGATE_RELEASED, plan.population, manifest_hash)
    print(report.model_dump_json(indent=2))


def _compare(args: argparse.Namespace) -> None:
    runs = []
    for directory in (args.baseline, args.candidate):
        plan, receipts = load_run(directory)
        if plan.population not in OPEN_POPULATIONS:
            raise RunRefused("sealed runs are compared by their custodian from released aggregates")
        tasks = {t.task_id: t for t in load_open_population(plan.population)}
        runs.append((plan, open_report(plan, receipts, tasks)))
    print(compare(runs[0], runs[1]).model_dump_json(indent=2))


def run_command(args: argparse.Namespace) -> None:
    """Raise ``CustodyError`` for every refusal, so the suite CLI reports it once."""
    try:
        match args.command:
            case "baseline-run":
                _run(args)
            case "baseline-summary":
                print(_report_of_open_run(args.run_dir)[1])
            case "baseline-release":
                _release(args)
            case "baseline-compare":
                _compare(args)
    except (RunRefused, LedgerError, Refused) as exc:
        raise CustodyError(str(exc)) from exc
    except ValueError as exc:
        # Validation messages quote their input, which may be sealed content.
        raise CustodyError(f"invalid input ({type(exc).__name__})") from exc
