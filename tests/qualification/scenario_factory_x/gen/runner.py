# © Artur Czarnecki. All rights reserved.

"""Run every sealed problem once, report all of them, then G-1..G-5 over the set.

The runner knows nothing about the problems: it hands each object to a ``ProblemRunner``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..common.preconditions import missing_preconditions
from ..common.run_bundle import (
    EngineeringMode,
    RunBundle,
    RunBundleRefused,
    TreeReader,
    environment_record,
    read_tree_state,
)
from ..measurement.records import parse_records
from ..measurement.report import ScenarioMeasurement, aggregate, measure_scenario
from ..measurement.values import RunContext
from .seal import (
    SEAL_RECORD,
    CustodyRecord,
    GenRefused,
    Problem,
    RevealRecord,
    current_seal,
    load_record,
    open_set,
    require_same_seal,
)


@dataclass(frozen=True)
class ProblemOutcome:
    """What one run gave. ``documents`` are the product records and observations as JSON."""

    completed: bool
    scenario_id: str
    documents: tuple[bytes, ...] = ()
    stopped_at: str | None = None
    stop_code: str | None = None


class ProblemRunner(Protocol):
    @property
    def human_actions(self) -> str:
        """``REAL_PERSON`` or ``SCRIPTED_DOUBLE``; a GEN run accepts the first only."""
        ...

    def run(self, problem: Problem) -> ProblemOutcome: ...


@dataclass(frozen=True)
class GenRequest:
    repo_root: Path
    reveal_record: Path
    custody_record: Path
    set_path: Path
    run_id: str
    engineering_mode: EngineeringMode
    seal_record: Path | None = None
    #: The product host the runner drives; it is asked for its test doubles.
    base_url: str | None = None


#: A GEN run reveals the set, so it is gated in every engineering mode (SFS-W5-04 depends).
RECORDS = ("GATE-SFX-ENTRY", "GATE-INTELLIGENCE-CONSUME", "GATE-SEF-CONSUME")
DECISIONS = ("OD-SFX-07",)


def missing_for(request: GenRequest, tree_state: TreeReader) -> list[str]:
    found = missing_preconditions(
        request.repo_root, records=RECORDS, decisions=DECISIONS, tree_state=tree_state, base_url=request.base_url
    )
    if request.base_url is None:
        found.append("input --base-url")
    return found


@dataclass(frozen=True)
class _ProblemRun:
    factory_sha: str
    environment: dict[str, str]
    runner: ProblemRunner
    request: GenRequest
    bundle: RunBundle


def run_sealed_set(
    request: GenRequest,
    runner_factory: Callable[[], ProblemRunner],
    *,
    tree_state: TreeReader = read_tree_state,
    preconditions: Callable[[GenRequest, TreeReader], list[str]] = missing_for,
) -> dict[str, Any]:
    # Order matters: an unready run reads nothing, and without a reveal record nothing else is read.
    missing = preconditions(request, tree_state)
    if missing:
        raise GenRefused("preconditions are not met: " + "; ".join(missing))
    reveal = load_record(request.reveal_record, RevealRecord, "reveal")
    custody = load_record(request.custody_record, CustodyRecord, "custody")
    seal_path = request.seal_record or request.repo_root / SEAL_RECORD
    try:
        seal = current_seal(seal_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise GenRefused("the seal record cannot be read") from error
    require_same_seal(seal, reveal, custody)
    _require_factory(request.repo_root, reveal.factory_sha, tree_state)
    problems = open_set(request.set_path, seal)
    runner = runner_factory()
    try:
        bundle = RunBundle.create(
            request.repo_root,
            request.run_id,
            reveal.factory_sha,
            engineering_mode=request.engineering_mode,
            purpose="QUALIFICATION_RUN",
            human_actions=runner.human_actions,
            tree_state=tree_state,
        )
    except RunBundleRefused as error:
        raise GenRefused(str(error)) from error

    rows: list[dict[str, Any]] = [
        {"problem_id": p.problem_id, "domain": p.domain, "status": "NOT_RUN"} for p in problems
    ]
    measurements: list[ScenarioMeasurement] = []
    environment = environment_record()
    report: dict[str, Any] = {
        "seal_record_id": seal.record_id,
        "digest_sha256": seal.digest_sha256,
        "factory_sha": reveal.factory_sha,
        "engineering_mode": request.engineering_mode,
        "evaluator": reveal.evaluator,
        "custodian": custody.custodian,
        "problems": rows,
        "result": "INCOMPLETE",
    }
    try:
        for problem, row in zip(problems, rows):
            run = _ProblemRun(reveal.factory_sha, environment, runner, request, bundle)
            measurement = _run_one(run, problem, row)
            if measurement is not None:
                measurements.append(measurement)
        report["g_metrics"] = _g_metrics(measurements)
        report["result"] = "REPORTED"
    finally:
        changed = _factory_change(request.repo_root, reveal.factory_sha, tree_state)
        if changed:
            report["result"] = "VOID"
            report["void_reason"] = changed
        bundle.add_json("gen_report.json", report)
        if not changed:
            bundle.seal()
    return report


def _factory_change(repo_root: Path, factory_sha: str, tree_state: TreeReader) -> str | None:
    try:
        state = tree_state(repo_root)
    except RunBundleRefused as error:
        return str(error)
    if state.head_sha != factory_sha or state.dirty_paths:
        return "the factory changed after the reveal; the GEN and REF runs are repeated"
    return None


def _require_factory(repo_root: Path, factory_sha: str, tree_state: TreeReader) -> None:
    changed = _factory_change(repo_root, factory_sha, tree_state)
    if changed:
        raise GenRefused(changed)


def _run_one(run: _ProblemRun, problem: Problem, row: dict[str, Any]) -> ScenarioMeasurement | None:
    """A failure is a reported result of that problem, never a reason to drop it."""
    try:
        outcome = run.runner.run(problem)
        row["status"] = "COMPLETED" if outcome.completed else "STOPPED"
        row["scenario_id"] = outcome.scenario_id
        row["stopped_at"], row["stop_code"] = outcome.stopped_at, outcome.stop_code
        row["artifacts"] = [
            run.bundle.add_artifact(f"records/{problem.problem_id}/{index:04d}.json", document)
            for index, document in enumerate(outcome.documents)
        ]
        context = RunContext(
            run_id=run.request.run_id,
            measurement_sha=run.factory_sha,
            clean_tree=True,
            environment=run.environment,
            engineering_mode=run.request.engineering_mode,
            set_id="GEN",
            scenario_id=outcome.scenario_id,
            purpose="QUALIFICATION_RUN",
        )
        measurement = measure_scenario(parse_records(outcome.documents), context)
    except Exception as error:  # every problem is reported, whatever broke
        row["status"] = "FAILED"
        row["error"] = f"{type(error).__name__}: {error}"
        return None
    row["metrics"] = [m.as_dict() for m in measurement.metrics if m.metric_id.startswith("G-")]
    return measurement


def _g_metrics(measurements: list[ScenarioMeasurement]) -> dict[str, Any]:
    if not measurements:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "no problem produced measurable records"}
    metrics = aggregate(measurements)["metrics"]
    return {key: value for key, value in metrics.items() if key.startswith("G-")}
