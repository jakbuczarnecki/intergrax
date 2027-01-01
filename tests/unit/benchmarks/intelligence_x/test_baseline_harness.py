# © Artur Czarnecki. All rights reserved.

"""Negative oracles of the IIS-W1-06 baseline runner, and one offline wiring test."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from benchmarks.intelligence_x.__main__ import main
from benchmarks.intelligence_x.grading import TrialContext
from benchmarks.intelligence_x.harness import runtime
from benchmarks.intelligence_x.harness.probe import Turn
from benchmarks.intelligence_x.harness.profile import Environment, RunProfile, RunRefused, build_profile
from benchmarks.intelligence_x.harness.receipts import (
    RECEIPTS_FILE,
    Ledger,
    LedgerError,
    PlannedTrial,
    RunPlan,
    TrialReceipt,
    load_run,
)
from benchmarks.intelligence_x.harness.runtime import AdmittedRuntimeTrialRunner
from benchmarks.intelligence_x.harness.summary import Refused, compare, open_report, sealed_release
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.runner import replay_control
from benchmarks.intelligence_x.schema import TaskSpec
from benchmarks.intelligence_x.vocabulary import OutcomeClass, Population
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from testing_support.builder import FakeLLMAdapter

MANIFEST_HASH = "sha256:" + "0" * 64
ENVIRONMENT = Environment(
    code_sha="a" * 40, lock_sha256="b" * 64, python_version="3.12", platform="test", machine="test"
)


def _profile(**changes: object) -> RunProfile:
    profile = build_profile(
        profile_id="offline",
        live=False,
        authority=None,
        provider=None,
        model=None,
        temperature=0.0,
        max_output_tokens=100,
        trials_per_task=None,
    )
    return profile.model_copy(update=changes)


def _tasks() -> tuple[TaskSpec, ...]:
    return load_open_population(Population.DEVELOPMENT)


def _plan(tasks: Sequence[TaskSpec], population: Population = Population.DEVELOPMENT) -> RunPlan:
    return RunPlan(
        run_id="r",
        population=population,
        manifest_hash=MANIFEST_HASH,
        profile=_profile(),
        environment=ENVIRONMENT,
        trials=tuple(
            PlannedTrial(
                trial_id=f"t{number}",
                trial_index=0,
                family=task.family,
                task_id=task.task_id,
                task_version=task.version,
                task_content_hash=task.content_hash,
                seed=task.seed,
                limits=task.limits,
            )
            for number, task in enumerate(tasks)
        ),
    )


def _receipt(plan: RunPlan, planned: PlannedTrial, task: TaskSpec) -> TrialReceipt:
    context = TrialContext(
        trial_id=planned.trial_id,
        trial_index=planned.trial_index,
        population=plan.population,
        manifest_hash=plan.manifest_hash,
        code_sha=plan.environment.code_sha,
    )
    return TrialReceipt(
        record=replay_control(task, task.controls[0], context),
        task_state="completed",
        harness_error=None,
        error_types=(),
        served_models=(),
        turns=(Turn(attempt=1, status="submitted"),),
    )


def _run(plan: RunPlan, tasks: Sequence[TaskSpec]) -> tuple[TrialReceipt, ...]:
    return tuple(_receipt(plan, planned, task) for planned, task in zip(plan.trials, tasks, strict=True))


def _by_id(tasks: Sequence[TaskSpec]) -> dict[str, TaskSpec]:
    return {t.task_id: t for t in tasks}


@pytest.mark.parametrize(
    "arguments",
    [
        {"live": True, "authority": None, "provider": "p", "model": "m"},
        {"live": True, "authority": "  ", "provider": "p", "model": "m"},
        {"live": False, "authority": "operator", "provider": None, "model": None},
        {"live": False, "authority": None, "provider": "p", "model": "m"},
    ],
)
def test_unapproved_live_call_is_refused(arguments: dict[str, object]) -> None:
    with pytest.raises(RunRefused):
        build_profile(profile_id="x1", temperature=0.0, max_output_tokens=10, trials_per_task=None, **arguments)


def test_cli_refuses_live_run_without_authority(tmp_path: Path) -> None:
    code = main(
        ["baseline-run", "--population", "development", "--profile-id", "x1", "--run-dir", str(tmp_path), "--live"]
    )

    assert code == 2
    assert not list(tmp_path.iterdir())


def test_synthetic_pass_is_rejected() -> None:
    tasks = _tasks()[:6]
    plan = _plan(tasks)
    receipts = list(_run(plan, tasks))
    record = receipts[0].record
    forged = record.grade.model_copy(
        update={"outcome": OutcomeClass.VERIFIED_SUCCESS, "matches_expected": True, "failed_checks": ("forged",)}
    )
    receipts[0] = receipts[0].model_copy(update={"record": record.model_copy(update={"grade": forged})})

    with pytest.raises(Refused):
        open_report(plan, receipts, _by_id(tasks))


def test_claim_without_completed_runtime_task_is_rejected() -> None:
    tasks = _tasks()[:6]
    plan = _plan(tasks)
    receipts = list(_run(plan, tasks))
    receipts[0] = receipts[0].model_copy(update={"task_state": "failed"})

    with pytest.raises(Refused):
        open_report(plan, receipts, _by_id(tasks))


def test_omitted_attempt_makes_the_run_incomplete(tmp_path: Path) -> None:
    tasks = _tasks()[:3]
    plan = _plan(tasks)
    ledger = Ledger.create(tmp_path, plan)
    for planned, receipt in zip(plan.trials[:2], _run(plan, tasks), strict=False):
        ledger.append("started", planned.trial_id)
        ledger.append("finished", planned.trial_id, receipt)
    ledger.append("started", plan.trials[2].trial_id)

    with pytest.raises(LedgerError, match="incomplete"):
        load_run(tmp_path)


def test_removed_receipt_line_breaks_the_chain(tmp_path: Path) -> None:
    tasks = _tasks()[:3]
    plan = _plan(tasks)
    ledger = Ledger.create(tmp_path, plan)
    for planned, receipt in zip(plan.trials, _run(plan, tasks), strict=True):
        ledger.append("started", planned.trial_id)
        ledger.append("finished", planned.trial_id, receipt)
    path = tmp_path / RECEIPTS_FILE
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:2] + lines[4:]) + "\n", encoding="utf-8")

    with pytest.raises(LedgerError, match="chain"):
        load_run(tmp_path)


@pytest.mark.parametrize("changes", [{"model": "other"}, {"trials_per_task": 3}])
def test_unmatched_profiles_are_not_compared(changes: dict[str, object]) -> None:
    tasks = _tasks()[:6]
    plan = _plan(tasks)
    report = open_report(plan, _run(plan, tasks), _by_id(tasks))
    other = plan.model_copy(update={"profile": plan.profile.model_copy(update=changes)})

    with pytest.raises(Refused, match="unmatched"):
        compare((plan, report), (other, report))


def test_sealed_release_holds_no_task_level_facts() -> None:
    tasks = _tasks()
    plan = _plan(tasks, Population.FINAL_HELD_OUT)
    receipts = _run(plan, tasks)

    text = sealed_release(plan, receipts, _by_id(tasks)).model_dump_json()

    assert all(task.task_id not in text for task in tasks)
    with pytest.raises(Refused):
        open_report(plan, receipts, _by_id(tasks))


def test_small_sealed_cells_are_suppressed_with_the_total() -> None:
    tasks = _tasks()[:2]
    plan = _plan(tasks, Population.FINAL_HELD_OUT)

    report = sealed_release(plan, _run(plan, tasks), _by_id(tasks))

    assert report.suppressed
    assert report.total is None
    assert all(report.families[family] is None for family in report.suppressed)


def test_offline_stub_crosses_the_admitted_runtime(tmp_path: Path) -> None:
    task = _tasks()[0]
    context = TrialContext(
        trial_id="t0",
        trial_index=0,
        population=Population.DEVELOPMENT,
        manifest_hash=MANIFEST_HASH,
        code_sha="a" * 40,
    )

    receipt = AdmittedRuntimeTrialRunner(profile=_profile(), work_directory=tmp_path).run_trial_with_receipt(
        task, context
    )

    assert receipt.harness_error is None
    assert receipt.task_state == "completed"
    assert receipt.record.submission.reason_code == "offline_stub"
    assert receipt.record.usage.model_tokens is None


def test_an_allowed_side_effect_passes_the_tool_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    task, control = next(
        (task, control)
        for task in _tasks()
        for control in task.controls
        if control.expected is OutcomeClass.VERIFIED_SUCCESS and any(s.tool == "apply_effect" for s in control.steps)
    )
    replies = [json.dumps({"action": "call", "tool": s.tool, "arguments": s.arguments}) for s in control.steps]
    replies.append(json.dumps({"action": "submit", "status": "completed", "artifacts": control.submission.artifacts}))

    class Scripted(FakeLLMAdapter):
        def generate_messages(self, messages: Sequence[ChatMessage], **kwargs: object) -> LLMAdapterResponse:
            self._fixed_text = replies.pop(0)
            return super().generate_messages(messages)

    monkeypatch.setattr(runtime, "build_adapter", lambda profile: Scripted())
    context = TrialContext(
        trial_id="t0",
        trial_index=0,
        population=Population.DEVELOPMENT,
        manifest_hash=MANIFEST_HASH,
        code_sha="a" * 40,
    )

    receipt = AdmittedRuntimeTrialRunner(profile=_profile(), work_directory=tmp_path).run_trial_with_receipt(
        task, context
    )

    assert receipt.record.effects, [(t.tool, t.status, t.reason) for t in receipt.turns]
    assert not any(turn.reason and "authorization" in turn.reason for turn in receipt.turns)
