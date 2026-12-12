# © Artur Czarnecki. All rights reserved.
"""Baseline metrics script: synthetic transcripts, no real session data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.dev import agent_env_metrics as metrics

DAY = "2026-12-08"


def _ts(minute: int, day: str = DAY) -> str:
    return f"{day}T10:{minute:02d}:00.000Z"


def _assistant(minute: int, ident: str, blocks: list[dict[str, Any]], usage: dict[str, int] | None = None) -> dict:
    use = usage or {
        "input_tokens": 2,
        "cache_creation_input_tokens": 10,
        "cache_read_input_tokens": 1000,
        "output_tokens": 5,
    }
    return {
        "type": "assistant",
        "isSidechain": False,
        "timestamp": _ts(minute),
        "message": {"id": ident, "usage": use, "content": blocks},
    }


def _bash(minute: int, ident: str, command: str) -> dict:
    block = {"type": "tool_use", "name": "Bash", "input": {"command": command}}
    return _assistant(minute, ident, [block])


def _user(minute: int, content: Any, origin: dict | None = None, meta: bool = False) -> dict:
    event: dict[str, Any] = {"type": "user", "timestamp": _ts(minute), "message": {"content": content}, "isMeta": meta}
    if origin is not None:
        event["origin"] = origin
    return event


def _write(path: Path, events: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    noise = [{"type": "data-flow-records", "records": []}, {"type": "api-request"}]
    path.write_text("\n".join(json.dumps(e) for e in [*noise, *events]) + "\nnot json\n", encoding="utf-8")


def _session(tmp: Path) -> Path:
    edit = {"type": "tool_use", "name": "Edit", "input": {"file_path": "x.py"}}
    text = {"type": "text", "text": "done\nWAITING: pr-merged 5\nESCALATION: contradiction\nPLAN COMPLETE"}
    events = [
        _user(0, "do the task", {"kind": "human"}),
        _user(1, [{"type": "tool_result", "content": "x"}]),
        _user(1, "<system-reminder>injected</system-reminder>"),
        _user(1, "result of a sub-agent", {"kind": "task-notification"}),
        _user(1, "peer text", {"kind": "peer", "from": "a"}, meta=True),
        _user(2, "typed without origin"),
        _assistant(3, "m1", [{"type": "thinking"}, text]),
        _assistant(
            3,
            "m1",
            [{"type": "tool_use", "name": "Read", "input": {}}],
            {"input_tokens": 2, "cache_read_input_tokens": 1000, "output_tokens": 9},
        ),
        _bash(4, "m2", "until [ -f done ]; do sleep 5; done"),
        _bash(5, "m3", "uv run pytest tests/unit/a tests/unit/b > .tmp/x.log 2>&1"),
        _bash(6, "m4", "uv run pytest tests/unit/a/test_x.py::test_y -q"),
        _bash(7, "m5", "uv run pytest tests/unit/c"),
        _bash(8, "m6", "uv run pytest tests/unit/a -k other"),
        _assistant(9, "m7", [edit]),
        _bash(10, "m8", "uv run pytest tests/unit/a"),
        _bash(11, "m9", "grep pytest notes.md"),
        {"type": "system", "subtype": "compact_boundary", "timestamp": _ts(12)},
        {"type": "pr-link", "prNumber": 7, "timestamp": _ts(13)},
        _user(14, "next", {"kind": "human"}),
        {"type": "pr-link", "prNumber": 8, "timestamp": _ts(20)},
    ]
    path = tmp / "s1.jsonl"
    _write(path, events)
    sub = [
        _assistant(
            15,
            "s1",
            [{"type": "text", "text": "ok"}],
            {"input_tokens": 1, "cache_read_input_tokens": 50, "output_tokens": 3},
        )
    ]
    _write(tmp / "s1" / "subagents" / "agent-a.jsonl", sub)
    return tmp


def test_session_metrics_count_each_signal_once(tmp_path: Path) -> None:
    result = metrics.build(_session(tmp_path), None, None, [])
    (row,) = result["sessions"]
    assert row["turns"] == 9 and row["subagent_turns"] == 1
    assert row["tokens_main"]["output"] == 9 + 5 * 8  # one response counted once, the larger usage wins
    assert row["tokens_subagents"]["cache_read"] == 50
    assert row["cache_read_per_main_turn"] == 1000
    assert row["compactions"] == 1
    assert row["operator_messages"] == 3  # typed, no-origin typed, "next"; results, reminders, hand-backs excluded
    assert (row["waiting"], row["escalation"], row["plan_complete"]) == (1, 1, 1)
    assert row["sleep_loops"] == 1
    assert row["pytest_invocations"] == 5
    assert row["pytest_overlapping"] == 1  # only the single test inside the earlier run; the -k, new target and
    assert row["test_overlap_ratio"] == 0.2  # post-edit runs are not overlaps
    assert row["wall_clock_s"] == 20 * 60 and row["active_s"] == 20 * 60
    assert result["totals"]["sessions"] == 1 and result["totals"]["turns"] == 9


def test_pytest_targets_and_coverage() -> None:
    assert metrics.pytest_targets("uv run pytest -q -k foo tests/a.py::t 2>&1 | tail -3") == [
        (frozenset({"tests/a.py::t"}), frozenset({"-k=foo"}))
    ]
    assert metrics.pytest_targets("python -m pytest") == [(frozenset(), frozenset())]
    assert metrics.pytest_targets("grep pytest x; ls") == []
    assert len(metrics.pytest_targets("pytest a && pytest b")) == 2
    now = metrics.parse_time(_ts(0))
    assert now is not None
    whole, one = (
        metrics.Run(now, frozenset(), frozenset(), 0),
        metrics.Run(now, frozenset({"tests/a.py"}), frozenset(), 0),
    )
    assert metrics.covers(whole, one) and not metrics.covers(one, whole) and metrics.covers(one, one)


def test_window_and_items(tmp_path: Path) -> None:
    root = _session(tmp_path)
    assert metrics.build(root, metrics.parse_time("2026-12-09T00:00:00Z"), None, [])["sessions"] == []
    out = metrics.build(root, None, None, [7, 8, 99])["items"]
    first, second, missing = out
    assert first["found"] and first["operator_interventions"] == 2 and first["tokens"]["cache_read"] == 9 * 1000
    assert second["found"] and second["operator_interventions"] == 1 and second["wall_clock_s"] == 7 * 60
    assert second["tokens"]["cache_read"] == 50  # the sub-agent response inside the window
    assert not missing["found"]


def test_main_writes_both_files_and_no_contents(tmp_path: Path) -> None:
    root = _session(tmp_path / "t")
    out = tmp_path / "out"
    assert metrics.main(["--dir", str(root), "--since", DAY, "--until", DAY, "--prs", "7", "--out", str(out)]) == 0
    data = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert data["totals"]["operator_messages"] == 3 and (out / "metrics.txt").read_text(encoding="utf-8")
    assert "typed without origin" not in json.dumps(data)
    assert metrics.goal_prs(None, "1, 2") == [1, 2]
