# © Artur Czarnecki. All rights reserved.
"""A4: one hook process per shell call and per Read; the advisory hints run inside the guard processes."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

HOOKS = Path(__file__).resolve().parents[3] / "scripts" / "hooks"
SETTINGS = HOOKS.parents[1] / ".claude" / "settings.json"


def _run(script: str, payload: dict[str, Any], tmp: Path, **env: str) -> dict[str, Any]:
    base = {k: v for k, v in os.environ.items() if k not in ("IGX_HOOKS", "IGX_TOKEN_HOOKS")}
    base.update({"IGX_HOOK_STATE_DIR": str(tmp / "state"), **env})
    done = subprocess.run(
        [sys.executable, str(HOOKS / script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=base,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)["hookSpecificOutput"] if done.stdout.strip() else {}  # type: ignore[no-any-return]


def _matching(tool: str) -> int:
    groups = json.loads(SETTINGS.read_text(encoding="utf-8"))["hooks"]["PreToolUse"]
    return sum(len(g["hooks"]) for g in groups if re.fullmatch(g.get("matcher", ".*"), tool) is not None)


def _bash(command: str, tmp: Path) -> dict[str, Any]:
    return {"session_id": "s", "tool_name": "Bash", "cwd": str(tmp), "tool_input": {"command": command}}


def test_one_pre_tool_process_per_shell_call_and_per_read() -> None:
    assert _matching("Bash") == 1
    assert _matching("PowerShell") == 1
    assert _matching("Read") == 1


def test_bash_guard_adds_the_pytest_log_hint(tmp_path: Path) -> None:
    payload = _bash("uv run pytest x", tmp_path)
    assert "Test run without a log file" in _run("igx_bash_guard.py", payload, tmp_path)["additionalContext"]
    logged = _bash("uv run pytest x > .tmp/a.log 2>&1", tmp_path)
    assert _run("igx_bash_guard.py", logged, tmp_path) == {}
    assert _run("igx_bash_guard.py", payload, tmp_path, IGX_TOKEN_HOOKS="0") == {}


def test_bash_guard_deny_is_not_masked_by_the_hint(tmp_path: Path) -> None:
    out = _run("igx_bash_guard.py", _bash("until [ -f done ]; do sleep 5; done; pytest", tmp_path), tmp_path)
    assert out.get("permissionDecision") == "deny"


def test_read_guard_has_no_budget_line_and_still_denies(tmp_path: Path) -> None:
    # Package C removed the advisory "prefer Grep" read budget on purpose (six hook registrations); what stays in
    # force is the deny of un-ranged large reads and of identical repeats, checked below.
    mid = tmp_path / "mid.txt"
    mid.write_text("line\n" * 450, encoding="utf-8")
    payload = {"session_id": "s", "tool_name": "Read", "tool_input": {"file_path": str(mid)}}
    assert _run("igx_read_guard.py", payload, tmp_path) == {}  # allowed, no advisory output any more
    repeat = _run("igx_read_guard.py", payload, tmp_path)
    assert repeat["permissionDecision"] == "deny" and "Repeat read" in repeat["permissionDecisionReason"]
    ranged = {**payload, "session_id": "t", "tool_input": {"file_path": str(mid), "limit": 5}}
    assert _run("igx_read_guard.py", ranged, tmp_path) == {}
    big = tmp_path / "big.md"
    big.write_text("# T\n" + "x" * 100_000, encoding="utf-8")
    denied = {"session_id": "u", "tool_name": "Read", "tool_input": {"file_path": str(big)}}
    assert _run("igx_read_guard.py", denied, tmp_path)["permissionDecision"] == "deny"
