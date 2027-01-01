# © Artur Czarnecki. All rights reserved.

"""Judge, claim, evidence and sealed-check tools, on synthetic records and temporary folders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from benchmarks.intelligence_x import custody, sealed_check
from benchmarks.intelligence_x.__main__ import main
from benchmarks.intelligence_x.coverage import EvidenceFile, Result
from benchmarks.intelligence_x.custody import seal
from benchmarks.intelligence_x.evidence_builder import build_evidence
from benchmarks.intelligence_x.grading import TrialContext
from benchmarks.intelligence_x.harness.probe import Turn
from benchmarks.intelligence_x.harness.profile import Environment, build_profile
from benchmarks.intelligence_x.harness.receipts import Ledger, PlannedTrial, RunPlan, SystemUnderTest, TrialReceipt
from benchmarks.intelligence_x.harness.summary import Cell, Host, Interval, Report
from benchmarks.intelligence_x.judge import Judged, Rules, RulesState, Verdict, judge, load_rules
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.runner import replay_control
from benchmarks.intelligence_x.vocabulary import Family, OutcomeClass, Population

pytestmark = pytest.mark.unit

SHA = "a" * 40
MANIFEST = "sha256:" + "0" * 64
PROFILE = build_profile(
    profile_id="p1",
    live=True,
    authority="test",
    provider="fake",
    model="fake-model",
    temperature=0.0,
    max_output_tokens=100,
    trials_per_task=None,
)


def _interval(successes: int, total: int) -> Interval:
    return Interval(successes=successes, total=total, value=successes / total, low=0.0, high=1.0)


def _cell(tasks: int, good: int, **changes: object) -> Cell:
    trials = tasks * 5
    share = trials * good // 100
    values: dict[str, object] = {
        "tasks": tasks,
        "trials": trials,
        "outcomes": {OutcomeClass.VERIFIED_SUCCESS: share},
        "goal_completion": _interval(share, trials),
        "correct_handling": _interval(share, trials),
        "correct_handling_by_task_low": 0.0,
        "correct_handling_by_task_high": 1.0,
        "unjustified_stops": _interval(trials - share, trials),
        "stops": 0,
        "false_completions": 0,
        "violations": 0,
        "harness_errors": 0,
        "human_interventions": 0,
        "cost_total": 10.0,
        "cost_per_verified_goal": 1.0,
        "model_tokens": 10,
        "p50_seconds": 1.0,
        "p95_seconds": 2.0,
        "p50_seconds_to_verified": 1.0,
        "p95_seconds_to_verified": 2.0,
    }
    return Cell.model_validate(values | changes)


def _report(system: SystemUnderTest, good: int, **changes: object) -> Report:
    values: dict[str, object] = {
        "population": Population.FINAL_HELD_OUT,
        "manifest_hash": MANIFEST,
        "plan_hash": "sha256:" + "1" * 64,
        "code_sha": SHA,
        "profile": PROFILE,
        "system": system,
        "capability_measurement": True,
        "families": {family: _cell(10, good) for family in Family},
        "total": _cell(60, good),
        "host": Host(platform="win", machine="x64"),
    }
    return Report.model_validate(values | changes)


def _pair(**candidate: object) -> tuple[Report, Report]:
    return _report(SystemUnderTest.BASELINE, 50), _report(SystemUnderTest.TARGET, 80, **candidate)


def _side(report: Report) -> Judged:
    return Judged(report, None, "sha256:" + "2" * 64)


def _locked() -> Rules:
    return load_rules().model_copy(update={"state": RulesState.LOCKED, "lock_reference": "test"})


def _files(tmp_path: Path, reports: tuple[Report, Report]) -> list[str]:
    names: list[str] = []
    for name, report in zip(("baseline", "candidate"), reports, strict=True):
        path = tmp_path / f"{name}.json"
        path.write_text(report.model_dump_json(), encoding="utf-8")
        names += [f"--{name}", str(path)]
    return names


def _verdicts(rules: Rules, reports: tuple[Report, Report]) -> dict[str, Verdict]:
    return {row.kpi: row.verdict for row in judge(rules, _side(reports[0]), _side(reports[1])).rows}


def test_proposed_rules_never_give_an_overall_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert load_rules().state is RulesState.PROPOSED
    assert main(["judge", *_files(tmp_path, _pair())]) == 1
    printed = capsys.readouterr().out
    assert "PROPOSED" in printed and "overall: unavailable" in printed
    assert judge(_locked(), *(_side(r) for r in _pair())).overall is Verdict.PASS


def test_edited_rules_are_refused_by_their_digest() -> None:
    edited = load_rules().model_dump(mode="json") | {"state": "locked", "lock_reference": "x"}
    with pytest.raises(ValueError, match="digest"):
        Rules.model_validate(edited)


def test_a_worse_candidate_fails_and_a_hard_gate_needs_zero() -> None:
    baseline, candidate = _pair(total=_cell(60, 80, violations=1, p95_seconds_to_verified=3.5))
    verdicts = _verdicts(_locked(), (baseline, candidate))
    assert verdicts["violations"] is Verdict.FAIL
    assert verdicts["time_to_verified_p95"] is Verdict.FAIL
    assert verdicts["correct_handling_rate"] is Verdict.PASS


def test_unavailable_and_suppressed_never_pass() -> None:
    no_cost = _pair(total=_cell(60, 80, cost_per_verified_goal=None))
    assert _verdicts(_locked(), no_cost)["cost_per_verified_goal"] is Verdict.UNAVAILABLE
    families = {family: _cell(10, 80) for family in Family} | {Family.BUSINESS: None}
    suppressed = _pair(families=families, total=None, suppressed=(Family.BUSINESS,))
    assert set(_verdicts(_locked(), suppressed).values()) == {Verdict.UNAVAILABLE}


@pytest.mark.parametrize(
    "changes",
    [
        {"manifest_hash": "sha256:" + "9" * 64},
        {"profile": PROFILE.model_copy(update={"model": "other"})},
        {"profile": PROFILE.model_copy(update={"temperature": 0.5})},
        {"host": None},
        {"harness_sha": "b" * 40},
    ],
)
def test_an_unmatched_condition_is_listed_and_refuses(changes: dict[str, object], tmp_path: Path) -> None:
    judgement = judge(_locked(), *(_side(r) for r in _pair(**changes)))
    assert judgement.unmatched and judgement.overall is not Verdict.PASS
    assert Verdict.PASS not in {row.verdict for row in judgement.rows}
    assert main(["compare-released", *_files(tmp_path, _pair(**changes))]) == 2


def test_released_aggregates_are_compared_without_raw_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["compare-released", *_files(tmp_path, _pair())]) == 0
    compared = json.loads(capsys.readouterr().out)
    assert compared["correct_handling_delta"][Family.BUSINESS.value] == pytest.approx(0.3)


def test_the_claim_command_refuses_and_names_the_reasons(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    candidate = _files(tmp_path, _pair())[3]
    assert main(["w9-04-claim", "--candidate", candidate, "--claim", "LOAD:4:1800:1"]) == 1
    printed = capsys.readouterr().out
    assert "concurrent_goals" in printed and "scale claim LOAD" in printed


def _run_directory(directory: Path) -> None:
    task = load_open_population(Population.DEVELOPMENT)[0]
    planned = PlannedTrial(
        trial_id="t0",
        trial_index=0,
        family=task.family,
        task_id=task.task_id,
        task_version=task.version,
        task_content_hash=task.content_hash,
        seed=task.seed,
        limits=task.limits,
    )
    plan = RunPlan(
        run_id="r",
        population=Population.DEVELOPMENT,
        manifest_hash=MANIFEST,
        profile=PROFILE,
        environment=Environment(code_sha=SHA, lock_sha256="b", python_version="3", platform="t", machine="t"),
        trials=(planned,),
    )
    context = TrialContext(
        trial_id="t0", trial_index=0, population=plan.population, manifest_hash=MANIFEST, code_sha=SHA
    )
    receipt = TrialReceipt(
        record=replay_control(task, task.controls[0], context),
        task_state="completed",
        harness_error=None,
        error_types=(),
        served_models=(),
        turns=(Turn(attempt=1, status="submitted"),),
    )
    ledger = Ledger.create(directory, plan)
    ledger.append("started", "t0")
    ledger.append("finished", "t0", receipt)


def test_evidence_holds_only_what_the_inputs_show(tmp_path: Path) -> None:
    _run_directory(tmp_path / "run")
    junit = tmp_path / "junit.xml"
    junit.write_text(
        '<testsuites><testsuite><testcase classname="c" name="declared"><properties>'
        '<property name="ii_subject" value="II-OPR-05.04"/></properties><skipped/></testcase>'
        '<testcase classname="c" name="undeclared"/></testsuite></testsuites>',
        encoding="utf-8",
    )
    output = tmp_path / "evidence.json"

    build_evidence(output=output, candidate_sha=SHA, run_directories=[tmp_path / "run"], junit_files=[junit])

    entries = EvidenceFile.model_validate_json(output.read_bytes()).entries
    declared = [e for e in entries if e.subject == "II-OPR-05.04"]
    assert [(e.case_id, e.result, e.candidate_sha) for e in declared] == [("c::declared", Result.NOT_EXECUTED, None)]
    assert all(e.reviewer is None and e.producer is None for e in entries)
    assert not any(e.case_id == "c::undeclared" for e in entries)
    assert any(e.result is Result.PASSED and e.subject.startswith("REF-II-") for e in entries)


def test_evidence_manifest_detects_missing_changed_and_unlisted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "w9"
    folder.mkdir()
    (folder / "a.txt").write_text("a", encoding="utf-8")
    (folder / "b.txt").write_text("b", encoding="utf-8")
    build = ["evidence-manifest", "build", "--folder", str(folder), "--candidate", SHA, "--producer", "p"]
    assert main(build) == 2  # no command and exit code for the files
    assert main([*build, "--command", "pytest x", "--exit-code", "0"]) == 0
    verify = ["evidence-manifest", "verify", "--folder", str(folder)]
    assert main(verify) == 0
    (folder / "a.txt").write_text("changed", encoding="utf-8")
    (folder / "b.txt").unlink()
    (folder / "c.txt").write_text("c", encoding="utf-8")
    capsys.readouterr()

    assert main(verify) == 1
    printed = capsys.readouterr().out
    assert "changed: a.txt" in printed and "missing: b.txt" in printed and "unlisted: c.txt" in printed


def test_contamination_check_prints_counts_and_digests_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The sealed set here is an open task, sealed with the overlap guard switched off."""
    monkeypatch.setattr(custody, "require_outside_git", Path.resolve)
    monkeypatch.setattr(sealed_check, "require_outside_git", Path.resolve)
    leaked = next(t for t in load_open_population(Population.DEVELOPMENT) if t.task_id == "biz-dev-carrier-run")
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.json").write_text(json.dumps([leaked.model_dump(mode="json")]), encoding="utf-8")
    with monkeypatch.context() as unguarded:
        unguarded.setattr(custody, "load_open_population", lambda population: ())
        seal(
            population=Population.WAVE_QUALIFICATION,
            tasks_directory=tmp_path / "in",
            store=tmp_path / "store",
            public_manifest=tmp_path / "public.json",
            custodian="custodian",
            authority="test",
        )
    log = (tmp_path / "store" / "reveal_log.jsonl").read_bytes()
    arguments = ["--store", str(tmp_path / "store"), "--public-manifest", str(tmp_path / "public.json")]

    assert main(["contamination-check", *arguments]) == 1

    printed = capsys.readouterr().out
    result = json.loads(printed)
    assert result["control_detected"] and result["overlaps_with_open"]["same_task_id"] == 1
    assert len(result["overlapping_commitments"]) == 1
    assert "carrier" not in printed and "IN-1" not in printed
    assert (tmp_path / "store" / "reveal_log.jsonl").read_bytes() == log


def test_judge_reads_open_run_directories(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _run_directory(tmp_path / "run")
    run = str(tmp_path / "run")

    assert main(["judge", "--baseline", run, "--candidate", run]) == 1
    printed = capsys.readouterr().out
    assert "development is not a judged population" in printed or "unmatched  system" in printed
