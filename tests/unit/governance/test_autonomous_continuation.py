# © Artur Czarnecki. All rights reserved.
"""Autonomous continuation and progress guarantee of the plan Stop hook (T-IGX-012-A, F05-F08)."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.governance.test_stop_guard import ACTIVE, _autostart, _blocked, _cli, _stop

ESC = "ESCALATION: missing-access\n- need a token"


def _plan(root: Path, body: str) -> None:
    (root / "plan.md").write_text("# Plan\n" + body, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / ".git").mkdir()
    _plan(tmp_path, "- [ ] one\n- [ ] two\n- [ ] three\n")
    assert _cli(tmp_path, "start", str(tmp_path / "plan.md"), "--unbound").returncode == 0
    return tmp_path


def test_waiting_with_independent_open_step_blocked_then_passes(repo: Path) -> None:
    out = _stop(repo, "WAITING: CI")
    assert _blocked(out) and "one" in out["reason"] and "unblocked open step" in out["reason"]
    assert _blocked(_stop(repo, "WAITING: CI"))  # counted into the one budget
    assert "PLAN STALLED" in _stop(repo, "WAITING: CI")["reason"]
    assert _stop(repo, "WAITING: CI") == {}


def test_waiting_on_one_pr_does_not_stop_independent_work(repo: Path) -> None:
    _plan(repo, "- [!] merge - waiting: operator merge PR #1\n- [ ] independent\n")
    out = _stop(repo, "WAITING: operator merge PR #1")
    assert _blocked(out) and "independent" in out["reason"]
    out = _stop(repo, "Done for now.")
    assert _blocked(out) and "independent" in out["reason"] and "waiting: <who>" in out["reason"]


def test_all_open_steps_blocked_waiting_and_escalation_pass(repo: Path) -> None:
    _plan(repo, "- [x] a\n- [!] b - waiting: operator\n- [!] c - waiting: reviewer\n")
    for _ in range(2):
        assert _stop(repo, "WAITING: operator merge") == {}
        assert _stop(repo, ESC) == {}
    assert (repo / ACTIVE).is_file()


def test_executor_completion_resume_turn_continues(repo: Path) -> None:
    _plan(repo, "- [x] a\n- [!] b - waiting: executor\n")
    assert _stop(repo, "WAITING: executor") == {}
    _plan(repo, "- [x] a\n- [x] b\n- [ ] c\n")  # resume turn: waited step done, another open
    out = _stop(repo, "Continuing later.")
    assert _blocked(out) and "c" in out["reason"]


def test_blocker_resolution_reactivates_guard(repo: Path) -> None:
    _plan(repo, "- [x] a\n- [!] b - missing token\n")
    assert _stop(repo, ESC) == {}
    assert _stop(repo, "Anything else?") == {}  # no unblocked step: allowed, plan kept
    _plan(repo, "- [x] a\n- [ ] b\n")  # blocker resolved
    out = _stop(repo, "Anything else?")
    assert _blocked(out) and "b" in out["reason"]


def test_escalation_does_not_silence_continuation(repo: Path) -> None:
    out = _stop(repo, ESC)
    assert _blocked(out) and "- [!]" in out["reason"]
    assert _blocked(_stop(repo, ESC))
    assert "PLAN STALLED" in _stop(repo, ESC)["reason"]  # the third counted stop asks for the stall report
    assert _stop(repo, "PLAN STALLED: one; two; three") == {}  # released: no ping-pong
    out = _stop(repo, "I will wait.")  # checkboxes unchanged, still continued after the release
    assert _blocked(out) and "one" in out["reason"]


def test_collision_resolved_and_new_blocker_changes_signature(repo: Path) -> None:
    _plan(repo, "- [x] a\n- [!] b - blocked\n- [ ] c\n")
    assert _blocked(_stop(repo, "plain"))
    _plan(repo, "- [x] a\n- [ ] b\n- [!] c - blocked\n")  # same done/open counts, different marks
    out = _stop(repo, "plain 2")
    assert _blocked(out) and "b" in out["reason"]


def test_operator_stop_is_final(repo: Path) -> None:
    assert _cli(repo, "stop").returncode == 0
    for text in ("WAITING: x", "plain stop", ESC):
        assert _stop(repo, text) == {}
    _autostart(repo, {"session_id": "s-1", "tool_input": {"planFilePath": str(repo / "plan.md")}})
    assert not (repo / ACTIVE).exists()
    assert _cli(repo, "start", str(repo / "plan.md")).returncode == 4
    assert _cli(repo, "start", str(repo / "plan.md"), "--resume", "--unbound").returncode == 0


def test_plan_complete_refused_until_all_done(repo: Path) -> None:
    out = _stop(repo, "PLAN COMPLETE")
    assert _blocked(out) and "refused" in out["reason"]
    _plan(repo, "- [x] a\n- [!] b - blocked\n")
    out = _stop(repo, "PLAN COMPLETE")
    assert _blocked(out) and "blocked" in out["reason"]
    assert (repo / ACTIVE).is_file()
    _plan(repo, "- [x] a\n- [x] b\n")
    assert _stop(repo, "PLAN COMPLETE") == {}
    assert not (repo / ACTIVE).exists()


def test_loop_bound_third_plain_stop_asks_for_plan_stalled(repo: Path) -> None:
    assert _blocked(_stop(repo, "plain"))
    assert _blocked(_stop(repo, "plain"))
    out = _stop(repo, "plain")
    assert _blocked(out) and "PLAN STALLED" in out["reason"]
    assert _stop(repo, "plain") == {}


def test_status_prints_owner(repo: Path) -> None:
    assert "owner unbound" in _cli(repo, "status").stdout
    assert _cli(repo, "start", str(repo / "plan.md"), "--session", "s-9").returncode == 0
    assert "owner s-9" in _cli(repo, "status").stdout


def test_waiting_refusal_counts_toward_loop_bound(repo: Path) -> None:
    assert _blocked(_stop(repo, "WAITING: CI"))
    assert _blocked(_stop(repo, "plain"))
    out = _stop(repo, "plain")  # one WAITING refusal + two plain stops: the budget asks for the stall report
    assert _blocked(out) and "PLAN STALLED" in out["reason"]
    assert _stop(repo, "plain") == {}
    _plan(repo, "- [ ] one\n- [ ] two\n- [ ] three\n- [ ] four\n")
    assert _blocked(_stop(repo, "plain"))
    assert _blocked(_stop(repo, "plain"))
    assert "PLAN STALLED" in _stop(repo, "WAITING: CI")["reason"]  # WAITING shares the budget
    assert _stop(repo, "WAITING: CI") == {}


def test_bad_escalation_refusal_counts_toward_loop_bound(repo: Path) -> None:
    assert _blocked(_stop(repo, "plain"))
    assert _blocked(_stop(repo, "ESCALATION: please decide"))  # not an Operator type: refused, counted
    out = _stop(repo, "plain")
    assert _blocked(out) and "PLAN STALLED" in out["reason"]
    assert _stop(repo, "plain") == {}
