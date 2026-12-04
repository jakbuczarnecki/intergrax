# © Artur Czarnecki. All rights reserved.
"""Local rolling monitor tests, without Claude or network calls."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from scripts.governance import token_budget as tb


def _record(message_id: str, timestamp: datetime, tokens: int) -> dict[str, Any]:
    return {
        "type": "assistant",
        "timestamp": timestamp.isoformat(),
        "message": {
            "id": message_id,
            "model": "claude-sonnet-5-5",
            "content": [{"text": "PRIVATE CONTENT"}],
            "usage": {"cache_read_input_tokens": tokens},
        },
    }


def _write(path: Path, *records: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def test_rolling_windows_dedup_stream_and_forks(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    recent = now - timedelta(minutes=5)
    older = now - timedelta(minutes=30)
    _write(
        tmp_path / "intergrax-a" / "main.jsonl",
        _record("old", now - timedelta(minutes=65), 900),
        _record("a", recent, 10),
        _record("a", recent, 20),
        _record("b", older, 30),
    )
    _write(
        tmp_path / "intergrax-a" / "main" / "subagents" / "agent-1.jsonl",
        _record("a", recent, 20),
        _record("c", recent, 40),
    )
    _write(tmp_path / "other-project" / "other.jsonl", _record("ignored", recent, 999))
    result = tb.snapshot(tmp_path, burst_limit=100, hour_limit=100, now=now)
    assert result["last_15m"]["processed_tokens"] == 60
    assert result["last_60m"]["processed_tokens"] == 90
    assert result["last_60m"]["requests"] == 3
    assert result["recent_main_sessions"] == result["recent_subagent_sessions"] == 1
    assert result["level"] == "WARNING"
    assert "PRIVATE CONTENT" not in json.dumps(result)
    assert str(tmp_path) not in json.dumps(result)
    assert tb.snapshot(tmp_path, burst_limit=60, now=now)["level"] == "EXCEEDED"


def test_missing_transcripts_are_not_claimed_as_normal(tmp_path: Path) -> None:
    assert tb.snapshot(tmp_path)["level"] == "UNKNOWN"
    with pytest.raises(ValueError):
        tb.snapshot(tmp_path, burst_limit=0)
