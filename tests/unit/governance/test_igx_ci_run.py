"""R3: a heavy profile runs in CI on an exact SHA (``igx_gov ci-run``) and the goal waits on that run; the local
Operator-mode switch is not touched. Pure decisions and probe verdicts; GitHub is never called."""

from __future__ import annotations

import pytest
from scripts.governance.igx_gov import ci_run
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc

SHA = "7de2d2c153f3962c65bf84b9f153bcbb86d208f9"
OLD = "a720d60a4881caf1fb0fa0ec039a3597bded6f59"


def _run(
    n: int, profile: str, sha: str, status: str = "completed", conclusion: str = "", head: str = "", branch: str = ""
) -> dict:
    return {
        "databaseId": n, "displayTitle": rc.ci_title(profile, sha), "headSha": head or sha,
        "headBranch": branch or "development",
        "status": status, "conclusion": conclusion, "url": f"https://ci/{n}",
    }  # fmt: skip


def test_a_profile_on_the_remote_head_is_dispatched_once_and_then_reused() -> None:
    assert ci_run.plan("enterprise", SHA, "fix/x", SHA, [], again=False)[0] == "dispatch"
    running = [_run(5, "enterprise", SHA, status="in_progress")]
    assert ci_run.plan("enterprise", SHA, "fix/x", SHA, running, again=False)[0] == "reuse"
    passed = [_run(5, "enterprise", SHA, conclusion="success")]
    assert ci_run.plan("enterprise", SHA, "fix/x", SHA, passed, again=False) == (
        "reuse", f"run 5 passed on {SHA}: https://ci/5"
    )  # fmt: skip


@pytest.mark.parametrize(
    ("profile", "sha", "head", "runs", "again", "why"),
    [
        ("smoke", SHA, SHA, [], False, "not a heavy CI profile"),
        ("full", SHA[:12], SHA, [], False, "full 40-hex"),
        ("full", SHA, OLD, [], False, "push it first"),  # the run would test another head
        ("full", SHA, SHA, [_run(3, "full", SHA, conclusion="failure")], False, "--again"),
        ("full", SHA, SHA, [_run(1, "full", OLD, "queued"), _run(2, "enterprise", OLD, "in_progress")], False, "limit"),
    ],
)
def test_refusals(profile: str, sha: str, head: str, runs: list, again: bool, why: str) -> None:
    action, text = ci_run.plan(profile, sha, "fix/x", head, runs, again)
    assert action == "refuse" and why in text


def test_a_failed_run_is_dispatched_again_only_on_request_and_diagnostics_need_no_remote_head() -> None:
    failed = [_run(3, "full", SHA, conclusion="failure")]
    assert ci_run.plan("full", SHA, "fix/x", SHA, failed, again=True)[0] == "dispatch"
    assert ci_run.plan("diagnostics_full", SHA, "development", None, [], again=False)[0] == "dispatch"


@pytest.mark.parametrize(
    ("runs", "want"),
    [
        ([_run(4, "full", SHA, conclusion="success")], "satisfied"),
        ([_run(4, "full", SHA, conclusion="failure")], "dead"),
        ([_run(4, "full", SHA, "in_progress")], "live"),
        ([_run(4, "full", SHA, conclusion="failure"), _run(9, "full", SHA, conclusion="success")], "satisfied"),
        ([_run(4, "full", SHA, conclusion="success", head=OLD)], "live"),  # ran on another head: not this run
        ([_run(4, "enterprise", SHA, conclusion="success")], "live"),  # another profile
        ([], "live"),
        (None, "live"),  # offline
    ],
)
def test_the_wait_on_a_heavy_run_follows_that_run(runs: list | None, want: str) -> None:
    assert rc.ref_verdict("checks", f"ci:full@{SHA}", None, runs) == want


def test_a_diagnostics_run_is_matched_by_the_sha_it_qualified() -> None:
    run = _run(4, "diagnostics_full", SHA, conclusion="success", head=OLD)  # started from development's head
    assert rc.ref_verdict("checks", f"ci:diagnostics_full@{SHA}", None, [run]) == "satisfied"


def test_diagnostics_evidence_comes_only_from_the_reviewed_workflow_on_development() -> None:
    run = _run(5, "diagnostics_full", SHA, conclusion="success", head=OLD, branch="fix/weakened-workflow")
    assert rc.ref_verdict("checks", f"ci:diagnostics_full@{SHA}", None, [run]) == "live"
    assert ci_run.plan("diagnostics_full", SHA, "fix/x", None, [], again=False)[0] == "refuse"
    assert ci_run.plan("diagnostics_full", SHA, "development", None, [], again=False)[0] == "dispatch"


def test_the_wait_text_names_the_run() -> None:
    assert goal.wait_ref(f"ci:enterprise@{SHA}") == f"ci:enterprise@{SHA}"
    assert rc.wait_target({"kind": "checks", "arg": f"ci:full@{SHA}"}) == f"ci:full@{SHA}"


def test_the_operator_heavy_switch_is_unchanged() -> None:
    """The channel adds no local admission: the variable stays the Operator's (guard and admission untouched)."""
    from testing_support import pytest_admission

    assert pytest_admission.HEAVY_ENV == "IGX_OPERATOR_HEAVY_TESTS"
    assert "IGX_OPERATOR_HEAVY_TESTS" not in ci_run.__dict__.values()


def test_pt_v03_is_a_sha_bound_heavy_profile_run_from_the_reviewed_workflow() -> None:
    assert "pt_v03" in ci_run.HEAVY
    assert ci_run.plan("pt_v03", SHA, "development", None, [], again=False)[0] == "dispatch"
    action, why = ci_run.plan("pt_v03", SHA, "fix/x", None, [], again=False)
    assert action == "refuse" and "only from development" in why
    assert ci_run.plan("pt_v03", SHA[:12], "development", None, [], again=False)[0] == "refuse"


def test_a_pt_v03_run_is_matched_by_title_and_the_sha_it_qualified() -> None:
    run = _run(6, "pt_v03", SHA, conclusion="success", head=OLD)  # started from development's head
    assert rc.ref_verdict("checks", f"ci:pt_v03@{SHA}", None, [run]) == "satisfied"
    assert rc.ci_run_of(f"ci:pt_v03@{SHA}", [run]) is run
    other = _run(7, "pt_v03", OLD, conclusion="success")  # another SHA: another title
    assert rc.ci_run_of(f"ci:pt_v03@{SHA}", [other]) is None
    assert rc.ref_verdict("checks", f"ci:pt_v03@{SHA}", None, [_run(8, "pt_v03", SHA, conclusion="failure")]) == "dead"
    forged = _run(9, "pt_v03", SHA, conclusion="success", head=OLD, branch="fix/weakened-workflow")
    assert rc.ref_verdict("checks", f"ci:pt_v03@{SHA}", None, [forged]) == "live"


def test_a_pt_v03_dispatch_passes_the_sha_as_qualification_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    class _Done:
        returncode, stdout, stderr = 0, "[]", ""

    monkeypatch.setattr(ci_run, "_gh", lambda args, cwd: calls.append(args) or _Done())
    assert ci_run.main(["--profile", "pt_v03", "--sha", SHA, "--ref", "development"]) == 0
    dispatch = calls[-1]
    assert dispatch[:2] == ["workflow", "run"] and "profile=pt_v03" in dispatch
    assert f"qualification_sha={SHA}" in dispatch


@pytest.mark.parametrize("profile", ["pt_b01", "pt_b02"])
def test_pt_b_profiles_are_sha_bound_heavy_profiles_run_from_the_reviewed_workflow(profile: str) -> None:
    assert profile in ci_run.HEAVY and profile in rc.SHA_BOUND_PROFILES
    assert ci_run.plan(profile, SHA, "development", None, [], again=False)[0] == "dispatch"
    action, why = ci_run.plan(profile, SHA, "fix/x", None, [], again=False)
    assert action == "refuse" and "only from development" in why
    assert ci_run.plan(profile, SHA[:12], "development", None, [], again=False)[0] == "refuse"


@pytest.mark.parametrize("profile", ["pt_b01", "pt_b02"])
def test_a_pt_b_run_is_matched_by_title_and_branch_and_rerun_only_with_again(profile: str) -> None:
    ref = f"ci:{profile}@{SHA}"
    run = _run(6, profile, SHA, conclusion="success", head=OLD)
    assert rc.ref_verdict("checks", ref, None, [run]) == "satisfied" and rc.ci_run_of(ref, [run]) is run
    assert rc.ci_run_of(ref, [_run(7, profile, OLD, conclusion="success")]) is None
    assert rc.ci_run_of(ref, [_run(7, "pt_v03", SHA, conclusion="success")]) is None  # another profile
    forged = _run(9, profile, SHA, conclusion="success", head=OLD, branch="fix/weakened-workflow")
    assert rc.ref_verdict("checks", ref, None, [forged]) == "live"
    failed = [_run(8, profile, SHA, conclusion="failure")]
    assert rc.ref_verdict("checks", ref, None, failed) == "dead"
    assert ci_run.plan(profile, SHA, "development", None, failed, again=False)[0] == "refuse"
    assert ci_run.plan(profile, SHA, "development", None, failed, again=True)[0] == "dispatch"


@pytest.mark.parametrize("profile", ["pt_b01", "pt_b02"])
def test_a_pt_b_dispatch_passes_the_sha_and_respects_the_running_limit(
    monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    busy = [_run(1, "full", OLD, "queued"), _run(2, "pt_v03", OLD, "in_progress")]
    assert ci_run.plan(profile, SHA, "development", None, busy, again=False)[0] == "refuse"
    calls: list[list[str]] = []

    class _Done:
        returncode, stdout, stderr = 0, "[]", ""

    monkeypatch.setattr(ci_run, "_gh", lambda args, cwd: calls.append(args) or _Done())
    assert ci_run.main(["--profile", profile, "--sha", SHA, "--ref", "development"]) == 0
    assert f"profile={profile}" in calls[-1] and f"qualification_sha={SHA}" in calls[-1]
