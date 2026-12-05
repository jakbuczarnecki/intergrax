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


VERIFIER = "local_55555555-5555-4555-8555-555555555555"
REPORT_PATH = "coordination/enterprise-campaign/0001-demo/REPORT.md"


def report_text(executor: str = MERGER, verifier: str = VERIFIER) -> str:
    receipt = {"executor_session": executor, "verifier": {"session_id": verifier}}
    return f"# REPORT\n\n<!-- FILE_EXCHANGE_RECEIPT -->\n```json\n{json.dumps(receipt)}\n```\n"


class FakeRunner:
    def __init__(
        self,
        pr: dict,
        *,
        ticket: str | None = None,
        remote: str = HEAD,
        diff: str = "",
        base_diff: str | None = None,
        behind: bool = False,
        resolves: bool = True,
        report: str | None = None,
    ) -> None:
        self.pr, self.ticket, self.remote, self.diff = pr, ticket or ticket_text(), remote, diff
        listed = "".join(f"{f['path']}\n" for f in pr.get("files") or ())
        self.base_diff = listed if base_diff is None else base_diff
        self.behind, self.resolves, self.report = behind, resolves, report or report_text()
        self.calls: list[list[str]] = []

    def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
        cmd = list(cmd)
        self.calls.append(cmd)
        if cmd[:3] == ["gh", "pr", "view"]:
            return 0, json.dumps(self.pr), ""
        if cmd[:2] == ["git", "ls-remote"]:
            return 0, f"{self.remote}\trefs/heads/igx/demo\n", ""
        if cmd[:2] == ["git", "rev-parse"]:
            return (0, HEAD, "") if self.resolves else (1, "", "unknown revision")
        if cmd[:2] == ["git", "show"]:
            rev, path = cmd[2].split(":", 1)
            if path == am.POLICY_REL:
                return (0, POLICY, "") if rev == am.BASE_REF else (128, "", "policy read from wrong rev")
            if path.endswith("REPORT.md"):
                return 0, self.report, ""
            return (0, self.ticket, "") if path == TICKET else (0, PLAN, "")
        if cmd[:2] == ["git", "merge-base"]:
            return (1, "", "") if self.behind and cmd[3] == am.BASE_REF else (0, "", "")
        if cmd[:2] == ["git", "diff"]:
            return 0, self.base_diff if "..." in cmd[-1] else self.diff, ""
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
        files=[{"path": REPORT_PATH}],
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


def test_c8_sees_protected_path_beyond_the_100_file_cap() -> None:
    """F-1: gh lists at most 100 files; the git diff against the fetched base adds the hidden protected path."""
    listed = [{"path": f"docs/bulk/{i:03d}.md"} for i in range(100)]
    hidden = "scripts/governance/agent_merge.py"
    diff = "".join(f"{f['path']}\n" for f in listed) + f"{hidden}\n"
    runner = FakeRunner(make_pr(files=listed, changedFiles=101), base_diff=diff)
    assert run(runner) == am.EXIT_HUMAN
    assert ["git", "diff", "--name-only", "--no-renames", f"{am.BASE_REF}...{HEAD}"] in runner.calls
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_c8_fails_closed_when_head_does_not_resolve() -> None:
    runner = FakeRunner(make_pr(), resolves=False)
    assert run(runner) == am.EXIT_TOOL
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_c8_fails_closed_when_changed_file_count_is_not_covered() -> None:
    runner = FakeRunner(make_pr(changedFiles=5))
    assert run(runner) == am.EXIT_TOOL


@pytest.mark.parametrize(
    "path",
    [
        ".Claude/settings.json",
        "agent-env/Rules/intergrax-core.md",
        "Scripts/hooks/x.py",
        "governance/Merge_Policy/protected_paths.yaml",
        ".GITHUB/workflows/ci.yml",
    ],
)
def test_c8_protected_paths_match_case_insensitively(path: str) -> None:
    """F-2: on a Windows checkout a case variant overwrites the protected file."""
    assert am.is_protected(path, am.load_policy(POLICY).protected)
    assert run(FakeRunner(make_pr(files=[{"path": path}]))) == am.EXIT_HUMAN


def test_c6_head_behind_fetched_base_blocks_even_when_clean() -> None:
    """F-4: GitHub reports CLEAN for a stale branch unless the ruleset requires up to date."""
    runner = FakeRunner(make_pr(), behind=True)
    assert run(runner) == am.EXIT_FAIL
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_policy_is_read_from_fetched_base_not_working_tree() -> None:
    """N-1: without an injected policy the guard reads it via git show origin/development:<policy>."""
    runner = FakeRunner(make_pr())
    assert am.run_guard("merge", 42, expect_sha=HEAD, session=MERGER, dry_run=True, run=runner) == 0
    fetch = next(c for c in runner.calls if c[:2] == ["git", "fetch"])
    assert f"+refs/heads/development:{am.BASE_REF}" in fetch
    assert ["git", "show", f"{am.BASE_REF}:{am.POLICY_REL}"] in runner.calls
    assert runner.calls.index(fetch) < runner.calls.index(["git", "show", f"{am.BASE_REF}:{am.POLICY_REL}"])


def fx_report_pr() -> dict:
    return make_pr(
        body="Publish report.",
        files=[{"path": REPORT_PATH}],
        statusCheckRollup=checks(["File Exchange / validate-file-exchange"]),
    )


@pytest.mark.parametrize(
    ("report", "needle"),
    [
        (report_text(executor=IMPL), "not the REPORT executor_session"),
        (report_text(verifier=MERGER), "equals the REPORT verifier"),
        ("# REPORT without receipt\n", "no single parseable"),
    ],
)
def test_file_exchange_report_role_match(report: str, needle: str) -> None:
    """F-3: the Executor publishes its own REPORT; the verifier never merges it."""
    verdict = evaluate(fx_report_pr(), report=report)
    assert verdict.code == am.EXIT_FAIL
    assert any(needle in e for e in verdict.errors), verdict.errors


def test_file_exchange_spec_needs_architect_session() -> None:
    """F-3: a SPEC is published by the Architect named in the PR body."""
    spec = {"files": [{"path": "coordination/x/0001-demo/SPEC.md"}]}
    rollup = checks(["File Exchange / validate-file-exchange"])
    missing = evaluate(make_pr(body="Publish spec.", statusCheckRollup=rollup, **spec))
    assert any("Architect session" in e for e in missing.errors)
    other = evaluate(make_pr(body=f"Architect session: {IMPL}\n", statusCheckRollup=rollup, **spec))
    assert other.code == am.EXIT_FAIL
    ok = evaluate(make_pr(body=f"Architect session: {MERGER}\n", statusCheckRollup=rollup, **spec))
    assert ok.code == am.EXIT_OK, ok.errors


@pytest.mark.parametrize(
    "protected",
    ["scripts/hooks/pre_push.py", ".claude/settings.json", "agent-env/rules/intergrax-core.md"],
)
def test_c8_rename_out_of_protected_path_requires_human_merge(tmp_path: Path, protected: str) -> None:
    """F-5: a real git rename lists both paths, so moving a protected file out of its path still hits C8."""

    def git(*args: str) -> str:
        return subprocess.run(  # noqa: S603
            ["git", "-C", str(tmp_path), *args],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-q", "-b", "development")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    source = tmp_path / protected
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("".join(f"line {i}\n" for i in range(40)), encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    git("update-ref", am.BASE_REF, "HEAD")
    moved = "docs/moved_file.txt"
    (tmp_path / "docs").mkdir(exist_ok=True)
    git("mv", protected, moved)
    git("commit", "-q", "-m", "move out")
    head = git("rev-parse", "HEAD")
    assert git("diff", "--name-only", f"{am.BASE_REF}...{head}") == moved  # default rename detection hides the source

    pr = make_pr(headRefOid=head, files=[{"path": moved}], changedFiles=1)  # GitHub lists only the new path

    def runner(cmd: Sequence[str]) -> tuple[int, str, str]:
        if list(cmd[:1]) == ["git"]:
            done = subprocess.run(["git", "-C", str(tmp_path), *cmd[1:]], capture_output=True, text=True, check=False)  # noqa: S603, S607
            return done.returncode, done.stdout, done.stderr
        raise AssertionError(f"unexpected call {cmd}")

    verdict = am.evaluate(runner, am.load_policy(POLICY), pr, expect_sha=head, session=MERGER)
    assert verdict.code == am.EXIT_HUMAN, verdict.errors
    assert any(protected in e for e in verdict.errors), verdict.errors
