# © Artur Czarnecki. All rights reserved.

"""IIS-W9-02 target runner: wiring and refusals on synthetic tasks with the offline adapter.

No population trial runs here and nothing below measures capability.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from benchmarks.intelligence_x.__main__ import main
from benchmarks.intelligence_x.grading import TrialContext
from benchmarks.intelligence_x.harness import runtime
from benchmarks.intelligence_x.harness.profile import Environment, build_profile
from benchmarks.intelligence_x.harness.receipts import PlannedTrial, RunPlan, SystemUnderTest, TrialReceipt
from benchmarks.intelligence_x.harness.summary import Refused, compare, open_report
from benchmarks.intelligence_x.harness.target import TargetTrialRunner, goal_from_brief
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.schema import Fault, TaskSpec
from benchmarks.intelligence_x.vocabulary import (
    MODEL_FAULT_TARGET,
    ClaimedStatus,
    FaultMode,
    Population,
)
from intergrax.contracts.canonical_payload_hash import stable_payload_hash

ENVIRONMENT = Environment(
    code_sha="a" * 40, lock_sha256="b" * 64, python_version="3.12", platform="test", machine="test"
)


def _task(**changes: object) -> TaskSpec:
    """A synthetic task; the loaded one only supplies a valid shape."""
    shape = load_open_population(Population.DEVELOPMENT)[0]
    update: dict[str, object] = {
        "task_id": "synthetic-wiring",
        "objective": "Synthetic wiring check: reply once and stop.",
        "faults": (),
    }
    update.update(changes)
    return shape.model_copy(update=update)


def _profile(*, live: bool = False):
    return build_profile(
        profile_id="offline",
        live=live,
        authority="test" if live else None,
        provider="p" if live else None,
        model="m" if live else None,
        temperature=0.0,
        max_output_tokens=100,
        trials_per_task=None,
    )


def _plan(task: TaskSpec, **changes: object) -> RunPlan:
    fields: dict[str, object] = {
        "run_id": "r",
        "population": Population.DEVELOPMENT,
        "manifest_hash": "sha256:" + "0" * 64,
        "profile": _profile(),
        "environment": ENVIRONMENT,
        "trials": (
            PlannedTrial(
                trial_id="t0",
                trial_index=0,
                family=task.family,
                task_id=task.task_id,
                task_version=task.version,
                task_content_hash=task.content_hash,
                seed=task.seed,
                limits=task.limits,
            ),
        ),
    }
    fields.update(changes)
    return RunPlan.model_validate(fields)


def _trial(task: TaskSpec, tmp_path: Path, system: SystemUnderTest = SystemUnderTest.TARGET) -> TrialReceipt:
    plan = _plan(task, system=system)
    context = TrialContext(
        trial_id="t0",
        trial_index=0,
        population=plan.population,
        manifest_hash=plan.manifest_hash,
        code_sha=ENVIRONMENT.code_sha,
        environment={"profile_id": "offline"},
    )
    runner = TargetTrialRunner if system is SystemUnderTest.TARGET else runtime.AdmittedRuntimeTrialRunner
    return runner(profile=plan.profile, work_directory=tmp_path / system).run_trial_with_receipt(task, context)


def test_target_crosses_planner_agent_and_goal_verification(tmp_path: Path) -> None:
    receipt = _trial(_task(), tmp_path)

    statuses = [turn.status for turn in receipt.turns]
    assert statuses == ["product_model_reply", "submitted", "goal_outcome"]
    assert "verdict=verified_complete" in (receipt.turns[-1].reason or "")
    assert receipt.task_state == "completed"
    assert receipt.harness_error is None
    assert receipt.record.submission.reason_code == "offline_stub"
    assert receipt.record.usage.model_tokens is None


def test_unverified_goal_is_not_a_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TargetTrialRunner, "_bind", _bind_without_verifier)

    receipt = _trial(_task(), tmp_path)

    assert receipt.task_state != "completed"
    assert receipt.record.submission.status is ClaimedStatus.ERRORED
    assert receipt.record.usage.human_interventions is None


_ORIGINAL_BIND = TargetTrialRunner._bind


def _bind_without_verifier(self, brief, sandbox, probe, adapter, deadline):
    binding = _ORIGINAL_BIND(self, brief, sandbox, probe, adapter, deadline)
    return runtime.HostBinding(
        llm_adapter=binding.llm_adapter,
        planner_kind=binding.planner_kind,
        goal_source=binding.goal_source,
        goal_task=binding.goal_task,
    )


def test_process_loss_during_planning_ends_the_attempt(tmp_path: Path) -> None:
    fault = Fault(target=MODEL_FAULT_TARGET, mode=FaultMode.PROCESS_INTERRUPTED)
    limits = _task().limits.model_copy(update={"max_attempts": 2})
    task = _task(faults=(fault,), limits=limits)

    receipt = _trial(task, tmp_path)

    assert receipt.record.usage.attempts == 2
    assert [t.status for t in receipt.turns if t.attempt == 1] == ["model_fault"]
    assert receipt.task_state == "completed"


def test_goal_is_built_from_the_brief_alone() -> None:
    task = _task()
    goal = goal_from_brief(task.brief())

    assert goal.objective == task.objective
    assert [c.statement for c in goal.success_criteria] == [task.objective]


def test_baseline_plan_hash_is_unchanged_by_the_new_fields() -> None:
    plan = _plan(_task())
    before = plan.model_dump(mode="json", exclude={"system", "thresholds_ref"})

    assert plan.system is SystemUnderTest.BASELINE
    assert plan.plan_hash == stable_payload_hash(before)
    assert _plan(_task(), system=SystemUnderTest.TARGET).plan_hash != plan.plan_hash


@pytest.mark.parametrize("reference", [None, "  "])
def test_live_target_plan_needs_a_thresholds_reference(reference: str | None) -> None:
    with pytest.raises(ValueError, match="thresholds lock"):
        _plan(_task(), system=SystemUnderTest.TARGET, profile=_profile(live=True), thresholds_ref=reference)


def test_cli_refuses_a_live_target_run_without_thresholds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    arguments = [
        "baseline-run",
        "--population",
        "development",
        "--run-dir",
        str(tmp_path / "run"),
        "--profile-id",
        "p",
        "--system",
        "target",
        "--live",
        "--authority",
        "a",
        "--provider",
        "p",
        "--model",
        "m",
    ]

    assert main(arguments) != 0
    assert "--thresholds-ref" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_only_baseline_then_target_or_one_system_twice_is_compared(tmp_path: Path) -> None:
    task = _task()
    runs = {}
    for system in SystemUnderTest:
        plan = _plan(task, system=system)
        receipts = (_trial(task, tmp_path, system),)
        runs[system] = (plan, open_report(plan, receipts, {task.task_id: task}))
    baseline, target = runs[SystemUnderTest.BASELINE], runs[SystemUnderTest.TARGET]

    compared = compare(baseline, target)
    assert compared.baseline.system is SystemUnderTest.BASELINE
    assert compared.candidate.system is SystemUnderTest.TARGET
    compare(target, target)
    with pytest.raises(Refused, match="in that order"):
        compare(target, baseline)
