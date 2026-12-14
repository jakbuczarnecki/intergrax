# © Artur Czarnecki. All rights reserved.
"""The Cursor stop dispatcher: SDD continuation first, goal reconcile second, everything else allows."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
from scripts.hooks import igx_cursor_stop_dispatch as dispatch
from scripts.hooks import igx_goal as goal


def _payload(root: Path, **extra: object) -> dict:
    return {"hook_event_name": "stop", "conversation_id": "c1", "generation_id": "g", "status": "completed",
            "loop_count": 0, "workspace_roots": [str(root)], **extra}  # fmt: skip


def _goal(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (root / ".git").mkdir(parents=True)
    monkeypatch.delenv("IGX_GOAL_MODE", raising=False)
    monkeypatch.setenv("IGX_GOAL_DIR", str(root / ".git" / "igx-goals"))
    assert goal.main(["open", "cg", "--order", "o", "--session", "c1"]) == 0
    args = ["item", "cg", "--id", "a", "--title", "do a", "--state", "ready", "--session", "c1", "--epoch", "1"]
    assert goal.main(args) == 0


def test_goal_refusal_becomes_a_followup_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _goal(tmp_path, monkeypatch)
    out = dispatch.decide(_payload(tmp_path))
    assert set(out) == {"followup_message"} and "a" in out["followup_message"]


def test_foreign_conversation_and_aborted_status_are_never_continued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _goal(tmp_path, monkeypatch)
    assert dispatch.decide(_payload(tmp_path, conversation_id="other")) == {}
    assert dispatch.decide(_payload(tmp_path, status="aborted")) == {}


def test_sdd_continuation_wins_and_goal_mode_off_allows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _goal(tmp_path, monkeypatch)
    import igx_sdd_cursor_stop as sdd_stop

    monkeypatch.setattr(sdd_stop, "handle_stop", lambda p: {"followup_message": "IGX-SDD CONTINUE: T"})
    assert dispatch.decide(_payload(tmp_path)) == {"followup_message": "IGX-SDD CONTINUE: T"}
    monkeypatch.setattr(sdd_stop, "handle_stop", lambda p: {})
    monkeypatch.setenv("IGX_GOAL_MODE", "off")
    assert dispatch.decide(_payload(tmp_path)) == {}


def test_main_fails_open_on_bad_input(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "stdin", type("S", (), {"buffer": io.BytesIO(b"not json")})())
    assert dispatch.main() == 0
    assert json.loads(capsys.readouterr().out) == {}
