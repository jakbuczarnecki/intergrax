# © Artur Czarnecki. All rights reserved.

"""Load runner: arrivals, bounded queue, tenants, faults and what may be claimed.

Stub runners and the offline adapter only; nothing here measures the product under load.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from benchmarks.intelligence_x.__main__ import main
from benchmarks.intelligence_x.grading import TrialContext, TrialRecord, Usage
from benchmarks.intelligence_x.harness import load_cli
from benchmarks.intelligence_x.harness.load import (
    build_result,
    measure_telemetry_overhead,
    run_load,
)
from benchmarks.intelligence_x.harness.load_cli import LoadReport
from benchmarks.intelligence_x.harness.profile import Environment, build_profile
from benchmarks.intelligence_x.harness.receipts import SystemUnderTest
from benchmarks.intelligence_x.harness.runtime import AdmittedRuntimeTrialRunner
from benchmarks.intelligence_x.harness.summary import Cell, Report
from benchmarks.intelligence_x.judge import Judged, claim_refusals
from benchmarks.intelligence_x.load_profiles import LoadProfile, LoadProfileName
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.runner import replay_control
from benchmarks.intelligence_x.schema import TaskSpec
from benchmarks.intelligence_x.vocabulary import FaultMode, Population

CONTEXT = TrialContext(
    trial_id="load",
    trial_index=0,
    population=Population.DEVELOPMENT,
    manifest_hash="sha256:" + "0" * 64,
    code_sha="a" * 40,
)


def _tasks() -> tuple[TaskSpec, ...]:
    return load_open_population(Population.DEVELOPMENT)


def _profile(**changes: object) -> LoadProfile:
    fields: dict[str, object] = {
        "name": LoadProfileName.LOAD,
        "base_concurrency": 1,
        "peak_concurrency": 1,
        "duration_seconds": 1,
        "max_queued": 1,
        "tenants": 1,
        "faulted_task_share": 0.0,
        "pass_condition": "test",
    }
    fields.update(changes)
    return LoadProfile.model_validate(fields)


class _StubRunner:
    def __init__(self, seconds: float = 0.0, wall: float = 1.0) -> None:
        self._seconds = seconds
        self._wall = wall
        self._lock = threading.Lock()
        self.tasks: list[TaskSpec] = []

    def run_trial(self, task: TaskSpec, context: TrialContext) -> TrialRecord:
        with self._lock:
            self.tasks.append(task)
        time.sleep(self._seconds)
        record = replay_control(task, task.controls[0], context)
        return record.model_copy(update={"usage": Usage(wall_seconds=self._wall, attempts=1)})


def test_full_queue_sheds_and_admitted_goals_are_not_lost() -> None:
    profile = _profile()
    runner = _StubRunner(seconds=0.4)
    outcome = run_load(profile, _tasks(), runner, CONTEXT, arrivals_per_second=50, scale=0.2)

    result = build_result(profile, outcome, arrivals_per_second=50, scale=0.2, live=True)

    assert (result.offered, result.finished, result.shed, result.lost) == (10, 2, 8, 0)
    assert len(runner.tasks) == result.finished + result.warmup_goals
    assert result.max_concurrent == 1 and result.max_queued == 1
    assert result.values["queue_seconds"] is not None and result.values["queue_seconds"] > 0.1
    assert result.values["concurrent_goals"] == 1
    assert result.values["telemetry_overhead"] is None and "telemetry_overhead" in result.unavailable
    assert result.topology == "single_process"
    assert result.scaled and result.measured == ()
    assert any("scaled" in refusal for refusal in result.claim_refusals)
    assert any("scale claim LOAD" in refusal for refusal in result.claim_refusals)


def test_tenants_take_turns_and_faults_follow_the_share() -> None:
    profile = _profile(
        name=LoadProfileName.MIXED_TENANT,
        base_concurrency=2,
        peak_concurrency=4,
        max_queued=32,
        tenants=4,
        faulted_task_share=0.25,
    )
    runner = _StubRunner()
    outcome = run_load(profile, _tasks(), runner, CONTEXT, arrivals_per_second=30, scale=0.2)

    result = build_result(profile, outcome, arrivals_per_second=30, scale=0.2, live=False)

    assert [phase.offered for phase in result.phases] == [2, 8]
    assert {name: t.offered for name, t in result.tenants.items()} == {
        "load-tenant-1": 3,
        "load-tenant-2": 3,
        "load-tenant-3": 2,
        "load-tenant-4": 2,
    }
    assert result.injected_faults == 2
    assert {task.inputs.tenant for task in runner.tasks} == set(result.tenants)
    assert sum(bool(t.faults) and t.faults[0].mode is FaultMode.UNAVAILABLE for t in runner.tasks) >= 2


def test_only_an_unscaled_live_run_states_a_measured_load() -> None:
    profile = _profile(max_queued=8)
    outcome = run_load(profile, _tasks(), _StubRunner(), CONTEXT, arrivals_per_second=3)

    live = build_result(profile, outcome, arrivals_per_second=3, scale=1.0, live=True)
    offline = build_result(profile, outcome, arrivals_per_second=3, scale=1.0, live=False)

    assert [(f.concurrency, f.duration_seconds, f.tenants) for f in live.measured] == [(1, 1, 1)]
    assert not any(r.startswith("scale claim") for r in live.claim_refusals)
    assert offline.measured == ()


def test_a_claim_takes_load_only_from_a_report_of_the_same_candidate() -> None:
    load_profile = _profile(max_queued=8)
    outcome = run_load(load_profile, _tasks(), _StubRunner(), CONTEXT, arrivals_per_second=3)
    settings = build_profile(
        profile_id="p1",
        live=True,
        authority="test",
        provider="fake",
        model="fake-model",
        temperature=0.0,
        max_output_tokens=100,
        trials_per_task=None,
    )
    environment = Environment(code_sha="a" * 40, lock_sha256="0", python_version="3.12", platform="win", machine="x64")
    total = Cell.model_construct(
        **{name: None for name in Cell.model_fields} | {"unavailable": {}, "model_calls": 1, "tool_calls": 1}
    )
    candidate = Judged(
        Report.model_construct(
            code_sha=environment.code_sha, system=SystemUnderTest.TARGET, profile=settings, total=total
        ),
        None,
        "sha256:" + "0" * 64,
    )
    same = LoadReport(
        run_id="r1",
        system=SystemUnderTest.TARGET,
        population=Population.DEVELOPMENT,
        manifest_hash="sha256:" + "0" * 64,
        profile=settings,
        environment=environment,
        thresholds_ref="t",
        result=build_result(load_profile, outcome, arrivals_per_second=3, scale=1.0, live=True),
    )
    other = same.model_copy(update={"environment": environment.model_copy(update={"code_sha": "b" * 40})})
    claimed = same.result.measured

    accepted = claim_refusals(candidate, None, claimed, [same])
    refused = claim_refusals(candidate, None, claimed, [same, other])

    assert not any(r.startswith(("scale claim", "concurrent_goals", "load report")) for r in accepted)
    assert refused[0] == "load report r1 does not match the candidate: code_sha"
    assert any(r.startswith("scale claim") for r in refused) and any(r.startswith("concurrent_goals") for r in refused)


def test_interrupted_goal_resumes_once_and_telemetry_can_be_switched_off(tmp_path: Path) -> None:
    profile = _profile(
        name=LoadProfileName.RECOVERY,
        base_concurrency=2,
        peak_concurrency=2,
        faulted_task_share=1.0,
        max_queued=4,
    )
    offline = build_profile(
        profile_id="offline",
        live=False,
        authority=None,
        provider=None,
        model=None,
        temperature=0.0,
        max_output_tokens=100,
        trials_per_task=None,
    )
    runner = AdmittedRuntimeTrialRunner(profile=offline, work_directory=tmp_path, durable_telemetry=False)

    outcome = run_load(profile, _tasks(), runner, CONTEXT, arrivals_per_second=1)
    result = build_result(profile, outcome, arrivals_per_second=1, scale=1.0, live=False)

    assert result.runner_errors == {}
    assert (result.interrupted.injected, result.interrupted.resumed_once) == (1, 1)
    assert result.values["recovery_seconds"] is not None
    assert result.values["resource_saturation"] is not None
    assert list(tmp_path.rglob("idempotency.db"))
    assert not list(tmp_path.rglob("trace.db")) and not list(tmp_path.rglob("runtime_events.db"))


def test_telemetry_overhead_needs_enough_complete_pairs() -> None:
    on, off = _StubRunner(wall=1.5), _StubRunner(wall=1.0)

    enough = measure_telemetry_overhead(on, off, _tasks(), CONTEXT, pairs=5)
    few = measure_telemetry_overhead(on, off, _tasks(), CONTEXT, pairs=4)

    assert enough.overhead_seconds == pytest.approx(0.5)
    assert few.overhead_seconds is None and few.unavailable is not None


def test_cli_writes_a_single_process_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    environment = Environment(
        code_sha="a" * 40, lock_sha256="b" * 64, python_version="3.12", platform="test", machine="test"
    )
    monkeypatch.setattr(load_cli, "collect_environment", lambda: environment)
    monkeypatch.setattr(load_cli, "TargetTrialRunner", lambda **_: _StubRunner())
    arguments = [
        "load-run",
        "--load-profile",
        "SPIKE",
        "--population",
        "development",
        "--profile-id",
        "offline",
        "--run-dir",
        str(tmp_path / "run"),
        "--arrivals-per-second",
        "5",
        "--scale",
        "0.001",
    ]

    assert main(arguments) == 0
    result = json.loads((tmp_path / "run" / load_cli.REPORT_FILE).read_text(encoding="utf-8"))["result"]
    rows = (tmp_path / "run" / load_cli.GOALS_FILE).read_text(encoding="utf-8").splitlines()

    assert (result["topology"], result["scaled"], result["measured"]) == ("single_process", True, [])
    assert len(rows) == result["offered"] == 10
    assert main(arguments) == 2
