# © Artur Czarnecki. All rights reserved.
"""``igx_gov review-record`` appends the review lines to the PR description (the review record)."""

from __future__ import annotations

import json
from collections.abc import Sequence

import pytest
from scripts.governance import agent_merge as am
from scripts.governance.igx_gov import review_record

IMPL = "local_11111111-1111-4111-8111-111111111111"
REVIEWER = "local_33333333-3333-4333-8333-333333333333"
HEAD = "a" * 40
BODY = f"Summary\n\nImplementer session: {IMPL}\n"


class Runner:
    def __init__(self, body: str = BODY, head: str = HEAD, state: str = "OPEN", remote: str = HEAD) -> None:
        self.pr = {
            "number": 7,
            "state": state,
            "headRefOid": head,
            "headRefName": "igx/x",
            "baseRefName": "development",
            "body": body,
        }
        self.remote = remote
        self.edited = ""

    def __call__(self, cmd: Sequence[str], env: object = None) -> tuple[int, str, str]:
        cmd = list(cmd)
        if cmd[:3] == ["gh", "pr", "view"]:
            return 0, json.dumps(self.pr), ""
        if cmd[:2] == ["git", "ls-remote"]:
            return 0, f"{self.remote}\trefs/heads/igx/x\n", ""
        if cmd[:3] == ["gh", "pr", "edit"]:
            with open(cmd[cmd.index("--body-file") + 1], encoding="utf-8") as fh:
                self.edited = fh.read()
        return 0, "", ""


@pytest.fixture(autouse=True)
def _self_check_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(am, "self_check", lambda _run: [])


def test_add_review_creates_the_section() -> None:
    out = review_record.add_review(BODY, HEAD, REVIEWER)
    assert out.endswith(f"## Review\n\nReview: PASS @ {HEAD}\nReviewer session: {REVIEWER}\n")


def test_add_review_appends_to_an_existing_section_and_keeps_later_sections() -> None:
    out = review_record.add_review("x\n\n## Review\n\nnotes\n\n## Tests\n\nok\n", HEAD, REVIEWER)
    assert f"notes\n\nReview: PASS @ {HEAD}\nReviewer session: {REVIEWER}\n" in out
    assert out.endswith("## Tests\n\nok\n")


def test_records_the_review_in_the_description() -> None:
    run = Runner()
    assert review_record.record(run, 7, HEAD, REVIEWER) == am.EXIT_OK
    assert f"Review: PASS @ {HEAD}" in run.edited
    assert f"Reviewer session: {REVIEWER}" in run.edited


def test_dry_run_writes_nothing() -> None:
    run = Runner()
    assert review_record.record(run, 7, HEAD, REVIEWER, dry_run=True) == am.EXIT_OK
    assert run.edited == ""


def test_the_implementer_cannot_review() -> None:
    run = Runner()
    assert review_record.record(run, 7, HEAD, IMPL) == am.EXIT_FAIL
    assert run.edited == ""


def test_description_without_one_implementer_line_is_refused() -> None:
    assert review_record.record(Runner(body="no session"), 7, HEAD, REVIEWER) == am.EXIT_FAIL


def test_stale_head_closed_pr_and_stale_remote_are_refused() -> None:
    assert review_record.record(Runner(head="b" * 40), 7, HEAD, REVIEWER) == am.EXIT_FAIL
    assert review_record.record(Runner(state="MERGED"), 7, HEAD, REVIEWER) == am.EXIT_FAIL
    assert review_record.record(Runner(remote="c" * 40), 7, HEAD, REVIEWER) == am.EXIT_FAIL


def test_bad_session_and_sha_are_refused() -> None:
    assert review_record.record(Runner(), 7, HEAD, "bare-id") == am.EXIT_FAIL
    assert review_record.record(Runner(), 7, "abc", REVIEWER) == am.EXIT_FAIL


def test_self_check_difference_needs_a_human(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(am, "self_check", lambda _run: ["scripts/governance/agent_merge.py"])
    run = Runner()
    assert review_record.record(run, 7, HEAD, REVIEWER) == am.EXIT_HUMAN
    assert run.edited == ""
