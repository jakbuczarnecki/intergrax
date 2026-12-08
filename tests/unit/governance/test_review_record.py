# © Artur Czarnecki. All rights reserved.
"""T-IGX-178-A: ``igx_gov review-record`` writes only the ticket review lines (C4 guarantee kept)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from scripts.governance import agent_merge as am
from scripts.governance.igx_gov import cli, review_record, review_run

TICKET = "governance/tickets/T-IGX-900-A.md"
IMPL = "local_11111111-1111-4111-8111-111111111111"
PREV = "local_22222222-2222-4222-8222-222222222222"
REVIEWER = "local_33333333-3333-4333-8333-333333333333"
TEXT = (
    "# T-IGX-900-A\n\n## Scope\n\nx\n\n## Approval\n\n"
    f"Implementer session: {IMPL}\nPrevious implementer sessions: {PREV}\n\n"
    "## Lifecycle state\n\nin_progress\n\n## Review\n\npending\n"
)


def _git(repo: Path, *args: str, env: Mapping[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],  # noqa: S607
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, **env} if env else None,
        check=False,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "igx/x")
    (repo / "governance" / "tickets").mkdir(parents=True)
    (repo / TICKET).write_text(TEXT, encoding="utf-8")
    (repo / "code.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    assert _git(repo, "commit", "-q", "-m", "work").returncode == 0
    _git(repo, "update-ref", am.BASE_REF, "HEAD")
    return repo


def _head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


class Fake:
    """Real git in ``repo``; GitHub, fetch, ls-remote and push are simulated."""

    def __init__(self, repo: Path, sha: str, **pr: object) -> None:
        self.repo, self.sha, self.pushed, self.created = repo, sha, [], []
        self.pr = {
            "number": 7,
            "state": "OPEN",
            "headRefOid": sha,
            "headRefName": "igx/x",
            "baseRefName": "development",
            "body": f"text\n\nRef: {TICKET}\n",
            **pr,
        }

    def __call__(self, cmd: Sequence[str], env: Mapping[str, str] | None = None) -> tuple[int, str, str]:
        cmd = list(cmd)
        if cmd[:3] == ["gh", "pr", "view"]:
            return 0, json.dumps(self.pr), ""
        if cmd[:2] == ["git", "fetch"]:
            return 0, "", ""
        if cmd[:2] == ["git", "ls-remote"]:
            return 0, f"{self.sha}\trefs/heads/igx/x\n", ""
        if cmd[:2] == ["git", "push"]:
            self.pushed.append(cmd[-1])
            return 0, "", ""
        if cmd[:3] == ["gh", "pr", "create"]:
            self.created.append(cmd)
            return 0, "https://example.invalid/pull/9" + chr(10), ""
        done = _git(self.repo, *cmd[1:], env=env)
        return done.returncode, done.stdout, done.stderr


@pytest.fixture(autouse=True)
def _clean_self_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(am, "self_check", lambda run, root=am.REPO: [])


def test_success_line_prints_the_full_new_head_sha(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sha = _head(repo)
    run = Fake(repo, sha)
    assert review_record.record(run, 7, TICKET, sha, REVIEWER, "ready_for_audit") == 0
    commit = run.pushed[0].split(":", 1)[0]
    assert len(commit) == 40 and capsys.readouterr().out.rstrip().endswith(f": {commit}")


def test_records_a_ticket_only_commit_on_top_of_the_reviewed_head(repo: Path) -> None:
    sha = _head(repo)
    run = Fake(repo, sha)
    assert review_record.record(run, 7, TICKET, sha, REVIEWER, "ready_for_audit") == 0
    assert len(run.pushed) == 1
    commit = run.pushed[0].split(":", 1)[0]
    assert _git(repo, "rev-parse", f"{commit}^").stdout.strip() == sha
    assert _git(repo, "diff", "--name-only", sha, commit).stdout.split() == [TICKET]
    text = _git(repo, "show", f"{commit}:{TICKET}").stdout
    assert f"Review: PASS @ {sha}\nReviewer session: {REVIEWER}" in text and "\nready_for_audit\n" in text
    assert "Ref: governance/tickets/T-IGX-900-A.md" in _git(repo, "log", "-1", "--format=%B", commit).stdout
    assert _git(repo, "status", "--porcelain").stdout == ""  # working tree untouched
    # C4 of the merge guard accepts the result; C5 still refuses an implementer as merger.
    verdict = am.Verdict()
    am.check_review(run, commit, TICKET, text, {IMPL, PREV}, "local_44444444-4444-4444-8444-444444444444", verdict,
                    mandate=False)  # fmt: skip
    assert verdict.errors == []
    verdict = am.Verdict()
    am.check_review(run, commit, TICKET, text, {IMPL, PREV}, PREV, verdict, mandate=True)
    assert any(e.startswith("C5: merging session equals the implementer") for e in verdict.errors)


@pytest.mark.parametrize("session", [IMPL, PREV])
def test_refuses_any_implementer_session(repo: Path, session: str) -> None:
    sha = _head(repo)
    run = Fake(repo, sha)
    assert review_record.record(run, 7, TICKET, sha, session) == am.EXIT_FAIL and run.pushed == []


@pytest.mark.parametrize(
    ("pr", "ticket", "sha_ok"),
    [
        ({"headRefOid": "b" * 40}, TICKET, True),
        ({"state": "MERGED"}, TICKET, True),
        ({"baseRefName": "main"}, TICKET, True),
        ({"body": "no ref"}, TICKET, True),
        ({}, "governance/tickets/../x.md", True),
        ({}, "scripts/governance/agent_merge.py", True),
        ({}, TICKET, False),
    ],
)
def test_refusals_write_nothing(repo: Path, pr: dict, ticket: str, sha_ok: bool) -> None:
    sha = _head(repo)
    run = Fake(repo, sha, **pr)
    assert review_record.record(run, 7, ticket, sha if sha_ok else "zz", REVIEWER) == am.EXIT_FAIL
    assert run.pushed == []


def test_self_check_difference_needs_a_human(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(am, "self_check", lambda run, root=am.REPO: ["scripts/governance/agent_merge.py"])
    sha = _head(repo)
    run = Fake(repo, sha)
    assert review_record.record(run, 7, TICKET, sha, REVIEWER) == am.EXIT_HUMAN and run.pushed == []


def test_add_review_creates_the_section_and_refuses_a_missing_state() -> None:
    text = "# T\n\n## Scope\n\nx\n"
    out = review_record.add_review(text, "a" * 40, REVIEWER, None)
    assert out.endswith(f"## Review\n\nReview: PASS @ {'a' * 40}\nReviewer session: {REVIEWER}\n")
    with pytest.raises(review_record.Refused):
        review_record.add_review(text, "a" * 40, REVIEWER, "ready_for_audit")


def test_cli_routes_review_record(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(review_record, "main", lambda argv=None, **_: seen.append(list(argv or [])) or 0)
    args = ["review-record", "--pr", "7", "--ticket", TICKET, "--sha", "a" * 40, "--session", REVIEWER]
    assert cli.main(args) == 0
    assert seen == [args[1:]]


def test_refuses_an_implementer_renamed_inside_the_pr(repo: Path) -> None:
    _git(repo, "update-ref", am.BASE_REF, "HEAD")
    (repo / TICKET).write_text(TEXT.replace(IMPL, REVIEWER), encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "rename")
    (repo / TICKET).write_text(TEXT, encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "rename back")
    sha = _head(repo)
    run = Fake(repo, sha)
    assert review_record.record(run, 7, TICKET, sha, REVIEWER) == am.EXIT_FAIL and run.pushed == []


def test_unreadable_ticket_history_is_a_tool_failure(repo: Path) -> None:
    """``history_implementers`` fails closed: a failing ``git log`` is a tool error, never an empty set."""
    _git(repo, "update-ref", "-d", am.BASE_REF)
    sha = _head(repo)
    run = Fake(repo, sha)
    with pytest.raises(am.ToolError):
        am.history_implementers(run, sha, TICKET)
    assert review_record.record(run, 7, TICKET, sha, REVIEWER) == am.EXIT_TOOL and run.pushed == []


def _landed(repo: Path, *, tamper: bool = False, with_ticket: bool = True) -> tuple[str, str]:
    """PR head (changes code.py) and its squash-like merge commit on the base; ``tamper`` lands different content."""
    base = _head(repo)
    (repo / "code.py").write_text("x = 2" + chr(10), encoding="utf-8")
    if with_ticket:
        (repo / TICKET).write_text(TEXT.replace("## Scope\n\nx\n", "## Scope\n\nx2\n", 1), encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "pr work")
    sha = _head(repo)
    tree = _git(repo, "rev-parse", f"{sha}^{{tree}}").stdout.strip()
    if tamper:
        (repo / "code.py").write_text("x = 3" + chr(10), encoding="utf-8")
        _git(repo, "add", "code.py")
        tree = _git(repo, "write-tree").stdout.strip()
    merged = _git(repo, "commit-tree", tree, "-p", base, "-m", "squash (#7)").stdout.strip()
    _git(repo, "update-ref", am.BASE_REF, merged)
    return sha, merged


def test_merged_pr_review_is_recorded_on_a_new_branch_and_opens_a_pr(repo: Path) -> None:
    sha, merged = _landed(repo)
    run = Fake(repo, sha, state="MERGED", mergeCommit={"oid": merged})
    assert review_record.record(run, 7, TICKET, sha, REVIEWER) == 0
    commit, ref = run.pushed[0].split(":", 1)
    assert ref == f"refs/heads/igx/review-t-igx-900-a-{sha[:8]}"
    assert _git(repo, "rev-parse", f"{commit}^").stdout.strip() == merged
    assert _git(repo, "diff", "--name-only", merged, commit).stdout.split() == [TICKET]
    text = _git(repo, "show", f"{commit}:{TICKET}").stdout
    assert f"Reviewed PR: #7 merged as {merged}" in text
    cmd = run.created[0]
    assert cmd[cmd.index("--title") + 1] == "T-IGX-900-A: record independent review PASS after merge"
    assert cmd[cmd.index("--body") + 1].count(f"Ref: {TICKET}") == 1
    # The merge guard classifies the record PR and accepts the identity; a landed tamper is refused.
    assert am.is_review_record(run, [TICKET], commit, TICKET)
    verdict = am.Verdict()
    am.check_review_record(run, text.split("## Review", 1)[1], sha, TICKET, verdict)
    assert verdict.errors == []


def test_merged_pr_dry_run_pushes_nothing_and_opens_no_pr(repo: Path) -> None:
    sha, merged = _landed(repo)
    run = Fake(repo, sha, state="MERGED", mergeCommit={"oid": merged})
    assert review_record.record(run, 7, TICKET, sha, REVIEWER, dry_run=True) == 0
    assert run.pushed == [] and run.created == []


def test_merged_pr_refuses_when_the_landed_change_differs(repo: Path) -> None:
    sha, merged = _landed(repo, tamper=True)
    run = Fake(repo, sha, state="MERGED", mergeCommit={"oid": merged})
    assert review_record.record(run, 7, TICKET, sha, REVIEWER) == am.EXIT_FAIL
    assert run.pushed == [] and run.created == []


@pytest.mark.parametrize("session", [IMPL, PREV])
def test_merged_pr_refuses_an_implementer_reviewer(repo: Path, session: str) -> None:
    sha, merged = _landed(repo)
    run = Fake(repo, sha, state="MERGED", mergeCommit={"oid": merged})
    assert review_record.record(run, 7, TICKET, sha, session) == am.EXIT_FAIL and run.pushed == []


def test_merged_pr_refuses_a_head_that_is_not_the_reviewed_sha(repo: Path) -> None:
    sha, merged = _landed(repo)
    run = Fake(repo, sha, state="MERGED", mergeCommit={"oid": merged}, headRefOid="b" * 40)
    assert review_record.record(run, 7, TICKET, sha, REVIEWER) == am.EXIT_FAIL and run.pushed == []


def test_record_pr_check_refuses_a_landed_tamper(repo: Path) -> None:
    sha, merged = _landed(repo, tamper=True)
    run = Fake(repo, sha, state="MERGED", mergeCommit={"oid": merged})
    body = chr(10).join(
        ["", f"Review: PASS @ {sha}", f"Reviewer session: {REVIEWER}", f"Reviewed PR: #7 merged as {merged}", ""]
    )
    verdict = am.Verdict()
    am.check_review_record(run, body, sha, TICKET, verdict)
    assert any("landed change differs" in e for e in verdict.errors)
    verdict = am.Verdict()
    am.check_review_record(run, body.replace("#7 merged", "#7 merged ").replace(merged, "e" * 40), sha, TICKET, verdict)
    assert any("not MERGED" in e or "lacks" in e for e in verdict.errors)


def _record_body(sha: str, merged: str) -> str:
    return chr(10).join(
        ["", f"Review: PASS @ {sha}", f"Reviewer session: {REVIEWER}", f"Reviewed PR: #7 merged as {merged}", ""]
    )


def test_record_pr_check_binds_the_ticket_to_the_named_pr(repo: Path) -> None:
    sha, merged = _landed(repo)
    ok = Fake(repo, sha, state="MERGED", mergeCommit={"oid": merged})
    verdict = am.Verdict()
    am.check_review_record(ok, _record_body(sha, merged), sha, TICKET, verdict)
    assert verdict.errors == []
    other_ref = "x\n\nRef: governance/tickets/T-IGX-901-A.md\n"
    other = Fake(repo, sha, state="MERGED", mergeCommit={"oid": merged}, body=other_ref)
    verdict = am.Verdict()
    am.check_review_record(other, _record_body(sha, merged), sha, TICKET, verdict)
    assert any("does not carry exactly" in e for e in verdict.errors)


def test_record_pr_check_needs_the_ticket_in_the_landed_change(repo: Path) -> None:
    sha, merged = _landed(repo, with_ticket=False)
    run = Fake(repo, sha, state="MERGED", mergeCommit={"oid": merged})
    verdict = am.Verdict()
    am.check_review_record(run, _record_body(sha, merged), sha, TICKET, verdict)
    assert any("does not include" in e for e in verdict.errors)


CLI_UUID = "0b8f6c1e-2d3a-4f5b-8c7d-9e0a1b2c3d4e"


def test_cli_session_is_refused_without_a_valid_transcript(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(am.ticket_approval_mod, "account_home", lambda: home)
    sha = _head(repo)
    run = Fake(repo, sha)
    assert review_record.record(run, 7, TICKET, sha, f"cli_{CLI_UUID}") == am.EXIT_FAIL and run.pushed == []
    records = [
        {"type": "user", "sessionId": CLI_UUID, "message": {"content": am.render_review_prompt(7, sha, TICKET)}},
        {
            "type": "assistant",
            "sessionId": CLI_UUID,
            "message": {"content": [{"type": "text", "text": f"ok\nVERDICT: PASS {sha}"}]},
        },
    ]
    path = home / ".claude" / "projects" / "p" / f"{CLI_UUID}.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    assert review_record.record(run, 7, TICKET, sha, f"cli_{CLI_UUID}") == 0 and len(run.pushed) == 1


@pytest.mark.parametrize("runner", ["guard", "record", "claude"])
def test_runners_survive_non_utf8_output(runner: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(review_run, "resolve_claude", lambda: sys.executable)
    run = {
        "guard": am.default_runner,
        "record": review_record.default_runner,
        "claude": lambda cmd: review_run.default_claude(cmd, tmp_path),
    }[runner]
    script = "import sys; sys.stderr.buffer.write(b'hook ' + bytes([191]) + b' failed'); sys.exit(3)"
    code, out, err = run((sys.executable, "-c", script))
    assert (code, out, err) == (3, "", "hook \ufffd failed")


@pytest.mark.parametrize("run", [am.default_runner, review_record.default_runner])
def test_identity_check_refuses_diffs_that_differ_only_in_invalid_bytes(
    repo: Path, run: am.Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(am, "REPO", repo)
    base = _head(repo)
    (repo / "legacy.txt").write_bytes(b"value " + bytes([128]))
    _git(repo, "add", "legacy.txt")
    _git(repo, "commit", "-q", "-m", "pr work")
    sha = _head(repo)
    (repo / "legacy.txt").write_bytes(b"value " + bytes([129]))
    _git(repo, "add", "legacy.txt")
    tree = _git(repo, "write-tree").stdout.strip()
    merged = _git(repo, "commit-tree", tree, "-p", base, "-m", "squash (#7)").stdout.strip()
    with pytest.raises(am.ToolError, match="not UTF-8"):
        am.landed_identity_error(run, merged, sha, TICKET)


def test_only_push_output_may_be_non_utf8() -> None:
    lossy = "a" + chr(0xDCBF)
    assert am.decoded(("git", "push"), 0, lossy, None) == (0, "a" + chr(0xFFFD), "")
    with pytest.raises(am.ToolError):
        am.decoded(("git", "show", "x"), 0, lossy, "")
