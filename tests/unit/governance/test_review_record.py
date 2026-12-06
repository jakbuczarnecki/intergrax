# © Artur Czarnecki. All rights reserved.
"""T-IGX-178-A: ``igx_gov review-record`` writes only the ticket review lines (C4 guarantee kept)."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from scripts.governance import agent_merge as am
from scripts.governance.igx_gov import cli, review_record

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
        self.repo, self.sha, self.pushed = repo, sha, []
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
        done = _git(self.repo, *cmd[1:], env=env)
        return done.returncode, done.stdout, done.stderr


@pytest.fixture(autouse=True)
def _clean_self_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(am, "self_check", lambda run, root=am.REPO: [])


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
