"""Regressions for publication readiness (case of a ticket PR handed to the Operator before CI was checked).

An Operator merge is asked for only after the guard found it ready, and session identities are validated before
publication with the same validator CI uses.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[3] / "scripts" / "hooks" / "igx_stop_guard.py"


def stop(tmp_path: Path, message: str, transcript: str = "", **extra: object) -> dict:
    path = tmp_path / "t.jsonl"
    path.write_text(transcript, encoding="utf-8")
    payload = {"last_assistant_message": message, "transcript_path": str(path), "cwd": str(tmp_path), **extra}
    done = subprocess.run(  # noqa: S603
        [sys.executable, str(HOOK)], input=json.dumps(payload), capture_output=True, text=True, check=True
    )
    return json.loads(done.stdout) if done.stdout.strip() else {}


@pytest.mark.parametrize(
    "message",
    [
        "WAITING: operator merge PR #1306 @ abc",
        "PR #1306 is on a protected path, please merge it.",
        "Prosze o merge Operatora dla PR 1306.",
        "Zmerguj https://github.com/o/r/pull/1306",
    ],
)
def test_operator_merge_request_without_guard_readiness_is_sent_back(tmp_path: Path, message: str) -> None:
    out = stop(tmp_path, message, "protected path: human merge")
    assert out.get("decision") == "block" and "OPERATOR MERGE READY" in out["reason"]


def test_request_after_real_readiness_passes_but_only_for_that_pr(tmp_path: Path) -> None:
    transcript = "OPERATOR MERGE READY: PR #1306 @ " + "a" * 40
    assert not stop(tmp_path, "WAITING: operator merge PR #1306 @ aaaa", transcript)
    assert stop(tmp_path, "WAITING: operator merge PR #130 @ aaaa", transcript)


def test_reports_without_a_request_and_a_second_stop_pass(tmp_path: Path) -> None:
    assert not stop(tmp_path, "PR #1306 is open, CI is running.")
    assert not stop(tmp_path, "WAITING: operator merge PR #1306", stop_hook_active=True)
