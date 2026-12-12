# © Artur Czarnecki. All rights reserved.
"""Tests for the advisory test-log hint hook (T-IGX-103-C)."""

from __future__ import annotations

import io
import json

import pytest
from scripts.hooks import igx_test_log_hint as hook


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IGX_TOKEN_HOOKS", raising=False)


def _bash(command: object) -> dict[str, object]:
    return {"tool_name": "Bash", "tool_input": {"command": command}}


def test_hints_for_pytest_without_a_log() -> None:
    out = hook.handle(_bash("uv run pytest tests/unit -q"))
    assert out is not None
    specific = out["hookSpecificOutput"]
    assert specific["hookEventName"] == "PreToolUse"  # type: ignore[index]
    assert ".tmp/session/<task>/pytest.log" in specific["additionalContext"]  # type: ignore[index]
    assert "permissionDecision" not in json.dumps(out)


@pytest.mark.parametrize(
    "command",
    [
        "uv run pytest -q > .tmp/session/t/pytest.log 2>&1",
        "uv run pytest -q | tail -5",
        "uv run pytest -q |tail -5",
        "uv run pytest -q | tee out.log",
        "git status",
    ],
)
def test_silent_when_logged_or_not_pytest(command: str) -> None:
    assert hook.handle(_bash(command)) is None


def test_silent_for_other_tools_and_malformed_input() -> None:
    assert hook.handle({"tool_name": "Read", "tool_input": {"command": "pytest"}}) is None
    assert hook.handle({"tool_name": "Bash", "tool_input": "pytest"}) is None
    assert hook.handle(_bash(None)) is None
    assert hook.handle({}) is None


def test_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IGX_TOKEN_HOOKS", "0")
    assert hook.handle(_bash("pytest")) is None


def test_main_always_exits_zero(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_bash("pytest -q"))))
    assert hook.main() == 0
    assert "additionalContext" in capsys.readouterr().out
    monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
    assert hook.main() == 0
    assert capsys.readouterr().out == ""
