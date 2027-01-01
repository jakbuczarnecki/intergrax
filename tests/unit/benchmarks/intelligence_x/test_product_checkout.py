# © Artur Czarnecki. All rights reserved.

"""The harness of one checkout measuring the product of another (IIS-W1-06)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from benchmarks.intelligence_x.grading import TrialRecord
from benchmarks.intelligence_x.harness import cli
from benchmarks.intelligence_x.harness.probe import Turn
from benchmarks.intelligence_x.harness.product import require_imported_from
from benchmarks.intelligence_x.harness.profile import (
    REPOSITORY_ROOT,
    Environment,
    RunRefused,
    build_profile,
)
from benchmarks.intelligence_x.harness.receipts import (
    LedgerError,
    RunPlan,
    SystemUnderTest,
    TrialReceipt,
    load_run,
)
from benchmarks.intelligence_x.harness.runtime import AdmittedRuntimeTrialRunner
from benchmarks.intelligence_x.harness.summary import compare, open_report
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.runner import replay_control
from benchmarks.intelligence_x.schema import TaskSpec
from benchmarks.intelligence_x.vocabulary import Population

PRODUCT_SHA = "a" * 40
HARNESS_SHA = "c" * 40


def _environment(code_sha: str = PRODUCT_SHA, harness_sha: str | None = None) -> Environment:
    return Environment(
        code_sha=code_sha,
        lock_sha256="b" * 64,
        python_version="3.12",
        platform="test",
        machine="test",
        harness_sha=harness_sha,
    )


def _plan(tasks: tuple[TaskSpec, ...], environment: Environment) -> RunPlan:
    profile = build_profile(
        profile_id="offline",
        live=False,
        authority=None,
        provider=None,
        model=None,
        temperature=0.0,
        max_output_tokens=100,
        trials_per_task=None,
    ).model_copy(update={"trials_per_task": 1})
    return cli._plan(Population.DEVELOPMENT, "sha256:" + "0" * 64, tasks, profile, environment)


def _receipts(plan: RunPlan, tasks: tuple[TaskSpec, ...]) -> tuple[TrialReceipt, ...]:
    records: list[TrialRecord] = [
        replay_control(
            task,
            task.controls[0],
            cli.TrialContext(
                trial_id=planned.trial_id,
                trial_index=0,
                population=plan.population,
                manifest_hash=plan.manifest_hash,
                code_sha=plan.environment.code_sha,
            ),
        )
        for planned, task in zip(plan.trials, tasks, strict=True)
    ]
    return tuple(
        TrialReceipt(
            record=record,
            task_state="completed",
            harness_error=None,
            error_types=(),
            served_models=(),
            turns=(Turn(attempt=1, status="submitted"),),
        )
        for record in records
    )


def test_a_single_checkout_keeps_the_earlier_record_form() -> None:
    plan = _plan(load_open_population(Population.DEVELOPMENT)[:1], _environment())
    split = plan.model_copy(update={"environment": _environment(harness_sha=HARNESS_SHA)})

    assert "harness_sha" not in plan.model_dump_json()
    assert RunPlan.model_validate_json(plan.model_dump_json()).plan_hash == plan.plan_hash
    assert RunPlan.model_validate_json(split.model_dump_json()).environment.harness_sha == HARNESS_SHA
    assert split.plan_hash != plan.plan_hash


@pytest.mark.parametrize(("candidate_sha", "matches"), [(HARNESS_SHA, True), ("d" * 40, False)])
def test_comparison_expects_another_product_and_reports_another_harness(candidate_sha: str, matches: bool) -> None:
    tasks = load_open_population(Population.DEVELOPMENT)[:6]
    by_id = {task.task_id: task for task in tasks}
    runs = []
    for environment in (_environment(harness_sha=HARNESS_SHA), _environment(code_sha=candidate_sha)):
        plan = _plan(tasks, environment)
        runs.append((plan, open_report(plan, _receipts(plan, tasks), by_id)))

    comparison = compare(runs[0], runs[1])

    assert comparison.baseline.code_sha != comparison.candidate.code_sha
    assert comparison.harness_sha_matches is matches


def test_a_product_imported_from_elsewhere_is_refused(tmp_path: Path) -> None:
    require_imported_from(REPOSITORY_ROOT)

    with pytest.raises(RunRefused, match="was imported from"):
        require_imported_from(tmp_path)


def test_a_product_root_without_a_product_is_refused(tmp_path: Path) -> None:
    completed = subprocess.run(
        (
            sys.executable,
            "-m",
            "benchmarks.intelligence_x.product_run",
            "baseline-run",
            "--product-root",
            str(tmp_path),
        ),
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert completed.returncode == 2
    assert "no intergrax package" in completed.stderr


def test_a_product_without_goal_support_is_a_baseline_but_not_a_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "benchmarks.intelligence_x.harness.target", None)

    assert cli._runner_type(SystemUnderTest.BASELINE) is AdmittedRuntimeTrialRunner
    with pytest.raises(RunRefused, match="goal support"):
        cli._runner_type(SystemUnderTest.TARGET)


def test_a_failed_product_proof_leaves_the_run_incomplete(tmp_path: Path) -> None:
    tasks = load_open_population(Population.DEVELOPMENT)[:1]
    plan = _plan(tasks, _environment(harness_sha=HARNESS_SHA))

    def refuse() -> None:
        raise RunRefused("the product checkout moved during the run")

    with pytest.raises(RunRefused):
        cli.execute_plan(plan, {task.task_id: task for task in tasks}, tmp_path, refuse)

    with pytest.raises(LedgerError, match="incomplete"):
        load_run(tmp_path)
