# © Artur Czarnecki. All rights reserved.
"""T-IGX-145-A: guarded agent merge (`igx_gov merge`) - one case per merge condition, stubbed gh/git, no network."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
from scripts.governance import agent_merge as am
from scripts.governance.igx_gov import cli
from scripts.governance.plan_digest import digest_text

ROOT = Path(__file__).resolve().parents[3]
POLICY = (ROOT / am.POLICY_REL).read_text(encoding="utf-8")
HEAD = "a" * 40
REVIEWED = "b" * 40
IMPL = "local_11111111-1111-4111-8111-111111111111"
DELEGATE = "local_22222222-2222-4222-8222-222222222222"
REVIEWER = "local_33333333-3333-4333-8333-333333333333"
MERGER = "local_44444444-4444-4444-8444-444444444444"
TICKET = "governance/tickets/T-IGX-999-A.md"
PLAN_PATH = "governance/tickets/plans/PLAN_T-IGX-999-A.md"
PLAN = "# PLAN T-IGX-999-A\n\nSteps.\n"


def ticket_text(*, reviewed: str = HEAD, reviewer: str = REVIEWER, state: str = "plan_approved") -> str:
    return (
        "# T-IGX-999-A | demo\n\n## Plan digest\n\n"
        f"Plan digest: {digest_text(PLAN)}\nPlan: {PLAN_PATH}\n\n## Approved\n\n"
        "Approved: operator-delegate @ 2026-12-05T10:00:00+01:00\n"
        f"Delegation: {TICKET}@{'c' * 40}\nDelegate session: {DELEGATE}\n\n"
        f"Implementer session: {IMPL}\n\n## Review\n\nReview: PASS @ {reviewed}\nReviewer session: {reviewer}\n\n"
        f"## Lifecycle state\n\n{state}\n"
    )


def checks(names: Sequence[str], conclusion: str = "SUCCESS") -> list[dict]:
    out = []
    for full in names:
        workflow, job = full.split(" / ", 1)
        out.append({"workflowName": workflow, "name": job, "status": "COMPLETED", "conclusion": conclusion})
    return out


def make_pr(**over: object) -> dict:
    policy = am.load_policy(POLICY)
    pr = {
        "number": 42,
        "headRefOid": HEAD,
        "headRefName": "igx/demo",
        "baseRefName": "development",
        "isDraft": False,
        "mergeable": "MERGEABLE",
        "mergeStateStatus": "CLEAN",
        "title": "Demo change",
        "body": f"Summary.\n\nRef: {TICKET}\n",
        "files": [{"path": "docs/project/demo.md"}],
        "statusCheckRollup": checks(policy.required_checks),
    }
    pr.update(over)
    return pr


class FakeRunner:
    def __init__(self, pr: dict, *, ticket: str | None = None, remote: str = HEAD, diff: str = "") -> None:
        self.pr, self.ticket, self.remote, self.diff = pr, ticket or ticket_text(), remote, diff
        self.calls: list[list[str]] = []

    def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
        cmd = list(cmd)
        self.calls.append(cmd)
        if cmd[:3] == ["gh", "pr", "view"]:
            return 0, json.dumps(self.pr), ""
        if cmd[:2] == ["git", "ls-remote"]:
            return 0, f"{self.remote}\trefs/heads/igx/demo\n", ""
        if cmd[:2] == ["git", "show"]:
            path = cmd[2].split(":", 1)[1]
            return (0, self.ticket, "") if path == TICKET else (0, PLAN, "")
        if cmd[:2] == ["git", "merge-base"]:
            return 0, "", ""
        if cmd[:2] == ["git", "diff"]:
            return 0, self.diff, ""
        return 0, "merged", ""  # git fetch, gh pr merge, gh pr ready


def run(runner: FakeRunner, action: str = "merge", *, sha: str = HEAD, session: str = MERGER, dry: bool = False) -> int:
    return am.run_guard(action, 42, expect_sha=sha, session=session, dry_run=dry, run=runner, policy_text=POLICY)


def evaluate(pr: dict, **kw: object) -> am.Verdict:
    runner = FakeRunner(pr, **kw)  # type: ignore[arg-type]
    return am.evaluate(runner, am.load_policy(POLICY), pr, expect_sha=HEAD, session=MERGER)


def test_all_conditions_pass_runs_exact_squash_merge() -> None:
    runner = FakeRunner(make_pr())
    assert run(runner) == 0
    merge = runner.calls[-1]
    assert merge[:8] == ["gh", "pr", "merge", "42", "--squash", "--match-head-commit", HEAD, "--subject"]
    assert merge[8] == "Demo change (#42)"
    assert merge[10].endswith(f"Ref: {TICKET}")
    assert "--admin" not in merge and "--auto" not in merge


def test_dry_run_does_not_merge() -> None:
    runner = FakeRunner(make_pr())
    assert run(runner, dry=True) == 0
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


@pytest.mark.parametrize(
    ("ticket", "needle"),
    [
        (ticket_text(state="plan_pending"), "C1: ticket state"),
        (ticket_text().replace(digest_text(PLAN), "0" * 64), "C1: plan digest mismatch"),
        (ticket_text().replace("Approved: operator-delegate @ 2026-12-05T10:00:00+01:00\n", ""), "C1:"),
        (ticket_text().replace(f"Delegate session: {DELEGATE}", f"Delegate session: {IMPL}"), "C1: delegate"),
    ],
)
def test_c1_ticket_not_approved_blocks(ticket: str, needle: str) -> None:
    verdict = evaluate(make_pr(), ticket=ticket)
    assert verdict.code == am.EXIT_FAIL
    assert any(e.startswith(needle) for e in verdict.errors), verdict.errors


def test_c1_pr_body_needs_one_ref() -> None:
    verdict = evaluate(make_pr(body="no trailer"))
    assert any("exactly one 'Ref:" in e for e in verdict.errors)


def test_c2_head_must_equal_pushed_sha() -> None:
    runner = FakeRunner(make_pr())
    assert run(runner, sha="d" * 40) == am.EXIT_FAIL
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_c2_origin_ref_must_equal_head() -> None:
    verdict = evaluate(make_pr(), remote="e" * 40)
    assert any(e.startswith("C2: origin/") for e in verdict.errors)


@pytest.mark.parametrize("conclusion", ["FAILURE", "CANCELLED", "TIMED_OUT"])
def test_c3_red_check_blocks(conclusion: str) -> None:
    pr = make_pr()
    pr["statusCheckRollup"][0]["conclusion"] = conclusion
    assert any(e.startswith("C3:") for e in evaluate(pr).errors)


def test_c3_pending_check_blocks() -> None:
    pr = make_pr()
    pr["statusCheckRollup"][0]["status"] = "IN_PROGRESS"
    assert any("PENDING" in e for e in evaluate(pr).errors)


def test_c3_missing_required_check_blocks() -> None:
    pr = make_pr()
    pr["statusCheckRollup"] = pr["statusCheckRollup"][1:]
    assert any("has not run" in e for e in evaluate(pr).errors)


def test_c4_reviewer_equal_implementer_blocks() -> None:
    verdict = evaluate(make_pr(), ticket=ticket_text(reviewer=IMPL))
    assert any(e.startswith("C4: reviewer session equals") for e in verdict.errors)


def test_c4_missing_review_blocks() -> None:
    text = ticket_text().split("## Review")[0] + "## Lifecycle state\n\nplan_approved\n"
    assert any(e.startswith("C4:") for e in evaluate(make_pr(), ticket=text).errors)


def test_c4_review_of_ancestor_allowed_when_only_ticket_changed() -> None:
    verdict = evaluate(make_pr(), ticket=ticket_text(reviewed=REVIEWED), diff=f"{TICKET}\n")
    assert verdict.code == am.EXIT_OK, verdict.errors


def test_c4_review_of_ancestor_blocks_when_code_changed_after() -> None:
    verdict = evaluate(make_pr(), ticket=ticket_text(reviewed=REVIEWED), diff=f"{TICKET}\nscripts/x.py\n")
    assert any("change more than the ticket" in e for e in verdict.errors)


def test_c5_merging_session_equal_implementer_blocks() -> None:
    runner = FakeRunner(make_pr())
    assert run(runner, session=IMPL) == am.EXIT_FAIL


def test_c5_merging_session_equal_reviewer_blocks() -> None:
    runner = FakeRunner(make_pr())
    assert run(runner, session=REVIEWER) == am.EXIT_FAIL


@pytest.mark.parametrize(
    "over",
    [
        {"isDraft": True, "mergeStateStatus": "DRAFT"},
        {"mergeable": "CONFLICTING", "mergeStateStatus": "DIRTY"},
        {"mergeStateStatus": "BEHIND"},
        {"baseRefName": "main"},
    ],
)
def test_c6_not_mergeable_blocks(over: dict) -> None:
    assert any(e.startswith("C6:") for e in evaluate(make_pr(**over)).errors)


@pytest.mark.parametrize(
    "path",
    [
        ".claude/settings.json",
        ".claude/settings.local.json",
        "scripts/hooks/igx_bash_guard.py",
        "agent-env/rules/intergrax-core.md",
        "governance/agent-control-plane/role_registry.yaml",
        "governance/TRUSTED_POLICY_PIN.yaml",
        "governance/merge_policy/protected_paths.yaml",
        "tests/unit/governance/test_claude_surface_unchanged.py",
        ".github/workflows/unit-tests.yml",
        "scripts/governance/agent_merge.py",
    ],
)
def test_c8_protected_path_requires_human_merge(path: str) -> None:
    runner = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": path}]))
    assert run(runner) == am.EXIT_HUMAN
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_file_exchange_report_pr_is_agent_mergeable_without_ticket() -> None:
    pr = make_pr(
        body="Publish report.",
        files=[{"path": "coordination/enterprise-campaign/0001-demo/REPORT.md"}],
        statusCheckRollup=checks(["File Exchange / validate-file-exchange"]),
    )
    runner = FakeRunner(pr)
    assert run(runner) == 0
    merge = runner.calls[-1]
    assert merge[:7] == ["gh", "pr", "merge", "42", "--squash", "--match-head-commit", HEAD]
    assert "Ref:" not in merge[10]


def test_file_exchange_needs_its_check() -> None:
    pr = make_pr(body="x", files=[{"path": "coordination/x/SPEC.md"}], statusCheckRollup=[])
    assert any("File Exchange" in e for e in evaluate(pr).errors)


def test_pr_ready_marks_draft_ready_only_when_conditions_pass() -> None:
    runner = FakeRunner(make_pr(isDraft=True, mergeStateStatus="DRAFT"))
    assert run(runner, "pr-ready") == 0
    assert runner.calls[-1] == ["gh", "pr", "ready", "42"]
    bad = FakeRunner(make_pr(isDraft=True, mergeStateStatus="DRAFT"), ticket=ticket_text(reviewer=IMPL))
    assert run(bad, "pr-ready") == am.EXIT_FAIL
    assert ["gh", "pr", "ready", "42"] not in bad.calls


def test_cli_routes_merge_subcommand(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}
    monkeypatch.setattr(am, "main", lambda argv, action: seen.update(argv=argv, action=action) or 0)
    assert cli.main(["merge", "--pr", "7", "--expect-sha", HEAD, "--session", MERGER, "--dry-run"]) == 0
    assert seen == {"argv": ["--pr", "7", "--expect-sha", HEAD, "--session", MERGER, "--dry-run"], "action": "merge"}


def test_squash_commit_resolves_as_file_exchange_publication_commit(tmp_path: Path) -> None:
    """A squash commit on the target is first-parent, so the acceptance resolver finds it as P."""

    def git(*args: str) -> str:
        return subprocess.run(  # noqa: S603
            ["git", "-C", str(tmp_path), *args],
            capture_output=True,
            text=True,
            check=True,  # noqa: S607
        ).stdout.strip()

    git("init", "-q", "-b", "development")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-q", "-m", "base")
    report = tmp_path / "coordination" / "x" / "REPORT.md"
    report.parent.mkdir(parents=True)
    report.write_text("report\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "Publish report (#1)")
    squash = git("rev-parse", "HEAD")
    resolved = git("log", "-1", "--first-parent", "--format=%H", "development", "--", "coordination/x/REPORT.md")
    assert resolved == squash
