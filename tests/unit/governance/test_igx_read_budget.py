# © Artur Czarnecki. All rights reserved.
"""Tests for the advisory read-budget hook (T-IGX-103-B)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from scripts.hooks import igx_read_budget as hook


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IGX_TOKEN_HOOKS", raising=False)
    monkeypatch.delenv("IGX_READ_MAX_LINES", raising=False)


def _file(tmp_path: Path, lines: int) -> Path:
    path = tmp_path / "f.txt"
    path.write_text("x\n" * lines, encoding="utf-8")
    return path


def _payload(path: Path | str, **tool_input: object) -> dict[str, object]:
    return {"tool_name": "Read", "tool_input": {"file_path": str(path), **tool_input}}


def test_nudges_for_long_file_without_range(tmp_path: Path) -> None:
    out = hook.handle(_payload(_file(tmp_path, 401)))
    assert out is not None
    specific = out["hookSpecificOutput"]
    assert specific["hookEventName"] == "PreToolUse"  # type: ignore[index]
    assert "offset/limit" in specific["additionalContext"]  # type: ignore[index]
    assert "permissionDecision" not in json.dumps(out)


def test_silent_at_threshold_and_for_short_files(tmp_path: Path) -> None:
    assert hook.handle(_payload(_file(tmp_path, 400))) is None
    assert hook.handle(_payload(_file(tmp_path, 3))) is None


def test_silent_when_offset_or_limit_is_set(tmp_path: Path) -> None:
    path = _file(tmp_path, 1000)
    assert hook.handle(_payload(path, offset=10)) is None
    assert hook.handle(_payload(path, limit=50)) is None


def test_threshold_is_configurable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _file(tmp_path, 50)
    monkeypatch.setenv("IGX_READ_MAX_LINES", "20")
    assert hook.handle(_payload(path)) is not None
    monkeypatch.setenv("IGX_READ_MAX_LINES", "junk")
    assert hook.handle(_payload(path)) is None  # falls back to 400


def test_silent_for_missing_binary_other_tool_and_bad_input(tmp_path: Path) -> None:
    binary = tmp_path / "b.bin"
    binary.write_bytes(b"\0\n" * 1000)
    assert hook.handle(_payload(tmp_path / "missing.txt")) is None
    assert hook.handle(_payload(binary)) is None
    assert hook.handle({"tool_name": "Grep", "tool_input": {"file_path": str(_file(tmp_path, 900))}}) is None
    assert hook.handle({"tool_name": "Read", "tool_input": "x"}) is None
    assert hook.handle({"tool_name": "Read", "tool_input": {}}) is None
    assert hook.handle({}) is None


def test_kill_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IGX_TOKEN_HOOKS", "0")
    assert hook.handle(_payload(_file(tmp_path, 900))) is None


def test_main_never_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_payload(_file(tmp_path, 900)))))
    assert hook.main() == 0
    assert "additionalContext" in capsys.readouterr().out
    for raw in ("not json", "[]", ""):
        monkeypatch.setattr("sys.stdin", io.StringIO(raw))
        assert hook.main() == 0
    assert capsys.readouterr().out == ""
