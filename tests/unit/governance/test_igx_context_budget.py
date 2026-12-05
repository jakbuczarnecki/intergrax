# © Artur Czarnecki. All rights reserved.
"""Tests for the advisory context-budget hook (T-PLAT-280-J)."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pytest
from scripts.hooks import igx_context_budget as hook


def _usage_line(total: int, model: str = "claude-sonnet-5-5") -> str:
    record = {
        "type": "assistant",
        "message": {
            "model": model,
            "usage": {
                "input_tokens": 2,
                "cache_creation_input_tokens": 1000,
                "cache_read_input_tokens": total - 1002,
                "output_tokens": 5,
            },
        },
    }
    return json.dumps(record)


def _transcript(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _payload(tmp_path: Path, transcript: Path, session: str = "s1") -> dict[str, object]:
    return {"session_id": session, "transcript_path": str(transcript), "cwd": str(tmp_path)}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("IGX_TOKEN_HOOKS", raising=False)
    monkeypatch.setenv("IGX_CONTEXT_WINDOW_TOKENS", "250000")
    (tmp_path / ".git").mkdir()


def test_silent_below_seventy_percent(tmp_path: Path) -> None:
    transcript = _transcript(tmp_path, _usage_line(150_000))  # 60% of 250k
    assert hook.handle(_payload(tmp_path, transcript)) is None


def test_warns_at_seventy_then_at_ninety_and_never_repeats(tmp_path: Path) -> None:
    payload = _payload(tmp_path, _transcript(tmp_path, _usage_line(180_000)))  # 72%
    first = hook.handle(payload)
    assert first is not None
    text = first["hookSpecificOutput"]["additionalContext"]  # type: ignore[index]
    assert "180k of 250k (72%)" in text and "Close the current step" in text
    assert hook.handle(payload) is None  # same threshold: once per session

    higher = _payload(tmp_path, _transcript(tmp_path, _usage_line(230_000)))  # 92%
    second = hook.handle(higher)
    assert second is not None
    assert "checkpoint" in second["hookSpecificOutput"]["additionalContext"]  # type: ignore[index]
    assert hook.handle(higher) is None


def test_reminders_re_arm_after_compaction(tmp_path: Path) -> None:
    assert hook.handle(_payload(tmp_path, _transcript(tmp_path, _usage_line(230_000)))) is not None  # 92%
    assert hook.handle(_payload(tmp_path, _transcript(tmp_path, _usage_line(60_000)))) is None  # compacted
    assert hook.handle(_payload(tmp_path, _transcript(tmp_path, _usage_line(180_000)))) is not None  # 72% again


def test_another_session_gets_its_own_warning(tmp_path: Path) -> None:
    transcript = _transcript(tmp_path, _usage_line(180_000))
    assert hook.handle(_payload(tmp_path, transcript, "a")) is not None
    assert hook.handle(_payload(tmp_path, transcript, "b")) is not None


def test_synthetic_and_broken_lines_are_skipped_and_latest_real_one_wins(tmp_path: Path) -> None:
    transcript = _transcript(
        tmp_path,
        _usage_line(240_000),
        "{broken",
        _usage_line(10_000_000, model="<synthetic>"),
    )
    assert hook.latest_context(transcript) == 240_000


def test_context_uses_the_last_assistant_message_not_the_largest(tmp_path: Path) -> None:
    transcript = _transcript(tmp_path, _usage_line(240_000), _usage_line(80_000))  # compacted
    assert hook.latest_context(transcript) == 80_000


def test_large_transcript_reads_only_the_tail(tmp_path: Path) -> None:
    filler = json.dumps({"type": "user", "message": {"content": "x" * 2000}})
    lines = [filler] * 1200 + [_usage_line(200_000)]
    transcript = _transcript(tmp_path, *lines)
    assert transcript.stat().st_size > hook.TAIL_BYTES
    started = time.perf_counter()
    assert hook.latest_context(transcript) == 200_000
    assert time.perf_counter() - started < 0.05


def test_missing_or_unusable_input_means_silence(tmp_path: Path) -> None:
    assert hook.handle({}) is None
    assert hook.handle({"session_id": "s", "transcript_path": str(tmp_path / "no"), "cwd": "x"}) is None
    empty = _transcript(tmp_path, "")
    assert hook.handle(_payload(tmp_path, empty)) is None


@pytest.mark.parametrize("session", ["../../evil", "..", "a/b", "", "***"])
def test_hostile_session_ids_cannot_write_outside_the_state_directory(tmp_path: Path, session: str) -> None:
    transcript = _transcript(tmp_path, _usage_line(240_000))
    hook.handle(_payload(tmp_path, transcript, session))
    state_dir = (tmp_path / hook.STATE_DIR).resolve()
    written = [p for p in tmp_path.rglob("*.json") if p.is_file()]
    assert all(state_dir in p.resolve().parents for p in written)


def test_window_and_kill_switch_from_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    transcript = _transcript(tmp_path, _usage_line(100_000))
    monkeypatch.setenv("IGX_CONTEXT_WINDOW_TOKENS", "120000")  # 83% of 120k
    assert hook.handle(_payload(tmp_path, transcript)) is not None
    monkeypatch.setenv("IGX_CONTEXT_WINDOW_TOKENS", "garbage")
    assert hook.window_tokens() == hook.DEFAULT_WINDOW
    monkeypatch.setenv("IGX_CONTEXT_WINDOW_TOKENS", "120000")
    monkeypatch.setenv("IGX_TOKEN_HOOKS", "0")
    assert hook.handle(_payload(tmp_path, transcript, "other")) is None


def test_main_never_fails_and_prints_json_when_it_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for stdin in ("", "nope", "[]", '{"transcript_path": 5}'):
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
        assert hook.main() == 0
    capsys.readouterr()
    payload = _payload(tmp_path, _transcript(tmp_path, _usage_line(240_000)), "main-test")
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert hook.main() == 0
    assert json.loads(capsys.readouterr().out)["hookSpecificOutput"]["hookEventName"] == ("PostToolUse")


def test_nested_cwd_shares_repository_state(tmp_path: Path) -> None:
    nested = tmp_path / "web" / "templates"
    nested.mkdir(parents=True)
    transcript = _transcript(tmp_path, _usage_line(180_000))
    assert hook.handle(_payload(nested, transcript)) is not None
    assert hook.handle(_payload(tmp_path, transcript)) is None
    assert (tmp_path / hook.STATE_DIR / "s1.json").is_file()
    assert not (nested / hook.STATE_DIR).exists()


def test_no_repository_does_not_create_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".git").rmdir()
    monkeypatch.setattr(hook, "find_repo_root", lambda _start: None)  # basetemp sits in a repo
    transcript = _transcript(tmp_path, _usage_line(180_000))
    assert hook.handle(_payload(tmp_path, transcript)) is None
    assert not (tmp_path / hook.STATE_DIR).exists()


def test_default_window_matches_project_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IGX_CONTEXT_WINDOW_TOKENS", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_AUTO_COMPACT_WINDOW", raising=False)
    assert hook.window_tokens() == 200_000
    monkeypatch.setenv("CLAUDE_CODE_AUTO_COMPACT_WINDOW", "180000")
    assert hook.window_tokens() == 180_000


def test_team_settings_window_drives_the_budget_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    # T-IGX-142-A: the hook warns at 70%/90% of the team window, which is 200000 again.
    team = json.loads((Path(__file__).resolve().parents[3] / ".claude" / "settings.json").read_text(encoding="utf-8"))
    monkeypatch.delenv("IGX_CONTEXT_WINDOW_TOKENS", raising=False)
    monkeypatch.setenv("CLAUDE_CODE_AUTO_COMPACT_WINDOW", team["env"]["CLAUDE_CODE_AUTO_COMPACT_WINDOW"])
    assert hook.window_tokens() == 200_000 == hook.DEFAULT_WINDOW
