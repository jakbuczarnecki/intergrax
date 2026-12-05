# © Artur Czarnecki. All rights reserved.
"""Tests for the deterministic token-usage analyser (DEVOS-TOKEN-X, A1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from scripts.governance import token_usage as tu


def _assistant(
    msg_id: str,
    *,
    model: str = "claude-sonnet-5-5",
    inp: int = 2,
    cc_1h: int = 0,
    cc_5m: int = 0,
    cr: int = 0,
    out: int = 10,
    thinking: int = 0,
    ts: str = "2026-11-10T10:00:00Z",
) -> dict[str, Any]:
    return {
        "type": "assistant",
        "timestamp": ts,
        "gitBranch": "feat/x",
        "effort": "high",
        "message": {
            "id": msg_id,
            "model": model,
            "content": [{"type": "text", "text": "SECRET PROMPT TEXT"}],
            "usage": {
                "input_tokens": inp,
                "cache_creation_input_tokens": cc_1h + cc_5m,
                "cache_read_input_tokens": cr,
                "output_tokens": out,
                "output_tokens_details": {"thinking_tokens": thinking},
                "cache_creation": {
                    "ephemeral_1h_input_tokens": cc_1h,
                    "ephemeral_5m_input_tokens": cc_5m,
                },
            },
        },
    }


def _write(path: Path, records: list[dict[str, Any]], extra_lines: tuple[str, ...] = ()) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r) for r in records] + list(extra_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_streaming_duplicates_are_counted_once_using_the_last_record(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "s.jsonl",
        [
            _assistant("m1", out=5, cr=100),
            _assistant("m1", out=50, cr=100),  # final streaming record wins
            _assistant("m2", out=7, cr=200),
        ],
    )
    session = tu.parse_transcript(path)
    assert len(session.requests) == 2
    assert [r.output for r in session.requests] == [50, 7]
    assert sum(r.cache_read for r in session.requests) == 300


def test_synthetic_empty_usage_and_broken_lines_are_skipped(tmp_path: Path) -> None:
    synthetic = _assistant("s1", model="<synthetic>")
    no_usage = _assistant("n1")
    del no_usage["message"]["usage"]
    path = _write(
        tmp_path / "s.jsonl",
        [synthetic, no_usage, _assistant("ok", cr=10)],
        extra_lines=("{not json", "[1, 2]", ""),
    )
    session = tu.parse_transcript(path)
    assert len(session.requests) == 1
    assert session.requests[0].cache_read == 10


def test_thinking_is_reported_but_not_added_to_output(tmp_path: Path) -> None:
    path = _write(tmp_path / "s.jsonl", [_assistant("m1", out=100, thinking=40)])
    request = tu.parse_transcript(path).requests[0]
    assert request.output == 100
    assert request.thinking == 40
    assert request.processed == request.context + 100


def test_cache_write_split_and_cost_per_tier() -> None:
    # Sonnet: 1M cache read = $0.10, 1M 1h write = $4, 1M 5m write = $2.5, 1M output = $10.
    r = tu.Request("claude-sonnet-5-5", 0, 1_000_000, 1_000_000, 1_000_000, 1_000_000, 0)
    assert r.cost_usd() == pytest.approx(0.10 + 4.0 + 2.5 + 10.0)
    opus = tu.Request("claude-opus-5-5", 1_000_000, 0, 0, 1_000_000, 0, 0)
    assert opus.cost_usd() == pytest.approx(4.0 + 0.20)


def test_unsplit_cache_creation_falls_back_to_five_minute_tier() -> None:
    usage = {"cache_creation_input_tokens": 1000, "output_tokens": 1}
    r = tu._request_from_usage("claude-sonnet-5-5", usage)
    assert (r.cache_write_5m, r.cache_write_1h) == (1000, 0)


def test_haiku_long_context_tier_applies_only_above_100k() -> None:
    short = tu.Request("claude-haiku-5-5", 0, 0, 0, 50_000, 1_000_000, 0)
    long_ = tu.Request("claude-haiku-5-5", 0, 0, 0, 150_000, 1_000_000, 0)
    assert short.cost_usd() == pytest.approx(50_000 * 0.01 / 1e6 + 0.50)
    assert long_.cost_usd() == pytest.approx(150_000 * 0.05 / 1e6 + 2.50)
    unknown = tu.Request("some-other-model", 10, 0, 0, 0, 10, 0)
    assert unknown.cost_usd() == 0.0


def test_subagents_are_linked_to_the_parent_and_filters_apply(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "D--proj-motiva-x" / "sess1.jsonl", [_assistant("a", cr=1000)])
    _write(
        root / "D--proj-motiva-x" / "sess1" / "subagents" / "agent-a1.jsonl",
        [_assistant("b", cr=500)],
    )
    _write(root / "D--proj-intergrax-y" / "other.jsonl", [_assistant("c", cr=9)])
    _write(root / "D--proj-unrelated" / "z.jsonl", [_assistant("d", cr=9)])
    sessions = tu.collect(root, include="motiva", exclude="intergrax")
    by_id = {s.session_id: s for s in sessions}
    assert set(by_id) == {"sess1", "agent-a1"}
    assert by_id["agent-a1"].parent_id == "sess1"
    assert by_id["agent-a1"].is_subagent and not by_id["sess1"].is_subagent
    report = tu.aggregate(sessions)
    assert report["sessions"] == {"main": 1, "subagent": 1}


def test_date_filter_uses_request_timestamps(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "motiva-a" / "old.jsonl", [_assistant("a", ts="2026-11-01T00:00:00Z")])
    _write(root / "motiva-a" / "new.jsonl", [_assistant("b", ts="2026-11-12T00:00:00Z")])
    ids = {s.session_id for s in tu.collect(root, since="2026-11-05", until="2026-11-30")}
    assert ids == {"new"}


def test_resumed_session_and_streaming_across_window_are_counted_once(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(
        root / "intergrax-p" / "s.jsonl",
        [
            _assistant("old", ts="2026-11-28T20:00:00Z", cr=999),
            _assistant("a", ts="2026-11-29T15:00:00Z", cr=10, out=1),
            _assistant("a", ts="2026-11-29T16:01:00Z", cr=10, out=5),
            _assistant("next", ts="2026-11-29T16:00:00Z", cr=200),
        ],
    )
    sessions = tu.collect(root, since="2026-11-29T16:00:00+01:00", until="2026-11-29T17:00:00+01:00")
    assert len(sessions) == 1
    assert len(sessions[0].requests) == 1
    assert sessions[0].requests[0].output == 5
    assert sessions[0].efforts == {"high": 1}
    totals = tu.aggregate(sessions)["totals_tokens"]
    assert totals["requests"] == 1
    assert totals["cache_read"] == 10
    assert totals["processed"] == 17


def test_subagent_in_window_keeps_parent_branch_outside_window(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "intergrax-p" / "s.jsonl", [_assistant("old", ts="2026-11-28T10:00:00Z")])
    sub = _assistant("a", ts="2026-11-29T10:00:00Z", cr=1_000_000)
    sub["gitBranch"] = ""
    _write(root / "intergrax-p" / "s" / "subagents" / "agent-a.jsonl", [sub])
    sessions = tu.collect(root, since="2026-11-29", until="2026-11-29")
    assert len(sessions) == 1
    assert sessions[0].is_subagent and sessions[0].branch == "feat/x"
    assert tu.branch_report(sessions, "feat/x")["turns"] == 1


def test_rejects_naive_timestamp_and_reversed_window(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        tu.collect(tmp_path, since="2026-11-29T15:00:00")
    with pytest.raises(ValueError):
        tu.collect(tmp_path, since="2026-11-30", until="2026-11-29")


def test_compaction_boundaries_are_counted(tmp_path: Path) -> None:
    boundary = {
        "type": "system",
        "subtype": "compact_boundary",
        "timestamp": "2026-11-10T11:00:00Z",
    }
    path = _write(tmp_path / "s.jsonl", [_assistant("a"), boundary, boundary, _assistant("b")])
    assert tu.parse_transcript(path).compactions == 2


def test_simulated_compaction_reduces_reads_only_when_context_exceeds_threshold() -> None:
    growing = [[100_000 + i * 10_000 for i in range(60)]]  # 100k -> 690k
    real, simulated = tu.simulate_threshold(growing, 250_000)
    assert simulated < real
    real2, simulated2 = tu.simulate_threshold(growing, 5_000_000)  # never reached
    assert simulated2 == real2
    flat = [[100_000] * 30]
    real3, simulated3 = tu.simulate_threshold(flat, 250_000)
    assert simulated3 == real3
    assert tu.simulate_threshold([[1, 2]], 10) == (0, 0)  # too short is ignored


def test_report_contains_no_message_text_or_user_paths(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "intergrax-p" / "s.jsonl", [_assistant("a", cr=1000, out=5)])
    sessions = tu.collect(root, include="intergrax")
    blob = json.dumps(tu.aggregate(sessions)) + tu.render_markdown(tu.aggregate(sessions))
    assert "SECRET PROMPT TEXT" not in blob
    assert str(tmp_path) not in blob
    assert "intergrax-p" not in blob


def test_cli_writes_report_files_and_signals_missing_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "projects"
    _write(root / "intergrax-p" / "s.jsonl", [_assistant("a", cr=1000, out=5)])
    out = tmp_path / "out"
    assert tu.main(["--projects-dir", str(root), "--out-dir", str(out)]) == 0
    assert (out / "token_usage.json").is_file() and (out / "token_usage.md").is_file()
    assert json.loads((out / "token_usage.json").read_text(encoding="utf-8"))["schema"] == ("token_usage_v1")
    capsys.readouterr()
    assert tu.main(["--projects-dir", str(root), "--include", "nomatch"]) == 1
    assert tu.main(["--projects-dir", str(tmp_path / "missing")]) == 2
    with pytest.raises(ValueError):
        tu.main(["--projects-dir", str(root), "--since", "not-a-date"])


def test_branch_cost_attributes_subagents_to_the_parent_branch(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    main_rec = _assistant("a", cr=1_000_000, out=0, inp=0)
    sub_rec = _assistant("b", cr=1_000_000, out=0, inp=0)
    sub_rec["gitBranch"] = ""  # a subagent record without a branch
    _write(root / "intergrax-p" / "s1.jsonl", [main_rec])
    _write(root / "intergrax-p" / "s1" / "subagents" / "agent-1.jsonl", [sub_rec])
    costs = tu.branch_costs(tu.collect(root, include="intergrax"))
    assert costs == {"feat/x": pytest.approx(0.20)}  # 2 x 1M cache read at $0.10


def test_branch_cost_quantiles_need_two_branches() -> None:
    assert tu._quantiles([1.0]) is None
    q = tu._quantiles([float(i) for i in range(1, 21)])
    assert q is not None and q["n"] == 20 and q["p50"] < q["p75"] < q["p90"]


def test_branch_report_sums_sessions_and_subagents(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "intergrax-p" / "s1.jsonl", [_assistant("a", cr=1_000_000, out=0, inp=0)])
    sub = _assistant("b", cr=1_000_000, out=0, inp=0)
    sub["gitBranch"] = ""
    _write(root / "intergrax-p" / "s1" / "subagents" / "agent-1.jsonl", [sub])
    other = _assistant("c", cr=5_000_000, out=0, inp=0)
    other["gitBranch"] = "feat/other"
    _write(root / "intergrax-p" / "s2.jsonl", [other])
    sessions = tu.collect(root, include="intergrax")
    report = tu.branch_report(sessions, "feat/x")
    assert (report["sessions"], report["subagents"]) == (1, 1)
    assert report["cost_usd"] == pytest.approx(0.2)
    assert "Branch feat/x: 1 sessions + 1 subagents" in tu.render_branch_report(report)
    assert tu.branch_report(sessions, "feat/none")["cost_usd"] == 0


def test_cli_branch_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "projects"
    _write(root / "intergrax-p" / "s.jsonl", [_assistant("a", cr=1_000_000, out=0, inp=0)])
    args = ["--projects-dir", str(root), "--branch", "feat/x"]
    assert tu.main(args) == 0
    assert "Branch feat/x" in capsys.readouterr().out
    assert tu.main([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["cost_usd"] == pytest.approx(0.1)


def _tool(name: str, **data: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": name, "name": name, "input": data}


def test_tools_dispatches_planning_and_subagent_models(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    plan = _assistant("p1", cr=1_000_000, out=0, inp=0)
    plan["message"]["content"] = [_tool("Read", file_path="a.py"), _tool("Read", file_path="a.py")]
    dispatch = _assistant("p2", cr=2_000_000, out=0, inp=0)
    dispatch["message"]["content"] = [_tool("Agent", subagent_type="igx-researcher")]
    later = _assistant("p3", cr=4_000_000, out=0, inp=0)
    later["message"]["content"] = [_tool("Agent", subagent_type="igx-reviewer", model="sonnet")]
    _write(root / "intergrax-p" / "s1.jsonl", [plan, dispatch, later])
    sub = _assistant("s", model="claude-opus-5-5", cr=10, out=0, inp=0)
    sub_path = _write(root / "intergrax-p" / "s1" / "subagents" / "agent-1.jsonl", [sub])
    meta = sub_path.with_name("agent-1.meta.json")
    meta.write_text(json.dumps({"agentType": "igx-researcher"}), encoding="utf-8")
    sessions = tu.collect(root, include="intergrax")
    main = next(s for s in sessions if not s.is_subagent)
    assert main.tools["Read"] == 2 and main.tools["Read.repeat"] == 1
    assert main.dispatches == {"igx-researcher:unset": 1, "igx-reviewer:sonnet": 1}
    assert main.planning_processed == 3_000_000  # the first two messages
    report = tu.aggregate(sessions)
    row = report["by_agent_type"]["igx-researcher"]
    assert row["models"] == {"opus": 1} and row["requested"] == {"unset": 1}
    assert "SECRET PROMPT TEXT" not in json.dumps(report)


def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    for key in ("USERPROFILE", "HOME"):
        monkeypatch.setenv(key, str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    return home


def test_default_roots_cover_home_config_dir_and_desktop_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _isolate_env(monkeypatch, tmp_path)
    (home / ".claude" / "projects").mkdir(parents=True)
    desktop = tmp_path / "local" / "ClaudeDesktopProfiles" / "prof1" / "code" / "projects"
    desktop.mkdir(parents=True)
    (tmp_path / "local" / "ClaudeDesktopProfiles" / "noproj" / "code").mkdir(parents=True)
    config = tmp_path / "cfg"
    (config / "projects").mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config))
    labels = [label for label, _ in tu.default_roots()]
    assert labels == ["default", "config-dir", "desktop:prof1"]


def test_default_roots_dedupe_resolved_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = _isolate_env(monkeypatch, tmp_path)
    (home / ".claude" / "projects").mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    assert [label for label, _ in tu.default_roots()] == ["default"]


def test_explicit_projects_dirs_replace_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate_env(monkeypatch, tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    assert tu.resolve_roots([a, b, a]) == [("dir1", a), ("dir2", b)]


def test_cli_merges_repeated_projects_dir_and_reports_root_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a / "intergrax-p" / "s1.jsonl", [_assistant("m1", cr=1000, out=5)])
    _write(b / "intergrax-p" / "s2.jsonl", [_assistant("m2", cr=1000, out=5)])
    assert tu.main(["--projects-dir", str(a), "--projects-dir", str(b), "--json"]) == 0
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["sessions"]["main"] == 2
    assert report["sessions_by_root"] == {"dir1": {"main": 1, "subagent": 0}, "dir2": {"main": 1, "subagent": 0}}
    assert str(tmp_path) not in out
    assert tu.main(["--projects-dir", str(tmp_path / "x"), "--projects-dir", str(b)]) == 0


def test_cli_uses_desktop_profile_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _isolate_env(monkeypatch, tmp_path)
    desktop = tmp_path / "local" / "ClaudeDesktopProfiles" / "p" / "code" / "projects"
    _write(desktop / "intergrax-p" / "s.jsonl", [_assistant("m", cr=1000, out=5)])
    assert tu.main(["--json"]) == 0
    assert "desktop:p" in json.loads(capsys.readouterr().out)["sessions_by_root"]
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "none"))
    assert tu.main([]) == 2  # no root exists


def test_weighted_tokens_use_standard_weights(tmp_path: Path) -> None:
    root = tmp_path / "r"
    _write(root / "intergrax-p" / "s.jsonl", [_assistant("m", inp=100, cc_5m=100, cc_1h=100, cr=1000, out=10)])
    report = tu.aggregate(tu.collect(root, include="intergrax"))
    expected = 100 + 1000 * 0.1 + 200 * 1.25 + 10 * 5
    assert report["totals_tokens"]["weighted"] == round(expected)
    assert report["weights"] == tu.WEIGHTS
    assert report["weighted_by_root"] == {"default": round(expected)}
    assert report["top_sessions"][0]["weighted_mtok"] == round(expected / tu.MTOK, 2)
    assert "Standard weighted tokens" in tu.render_markdown(report)
    assert "by_hour" not in report


def test_by_hour_table_is_aggregates_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "r"
    records = [
        _assistant("m1", inp=10, cr=90, out=2, ts="2026-11-10T10:05:00Z"),
        _assistant("m2", inp=30, cr=70, out=4, ts="2026-11-10T10:08:00Z"),
        _assistant("m3", inp=50, cr=50, out=6, ts="2026-11-10T12:10:00Z"),
    ]
    _write(root / "intergrax-p" / "s.jsonl", records)
    rows = tu.by_hour(tu.collect(root, include="intergrax"))
    assert [r["calls"] for r in rows] == [2, 1]
    assert rows[0]["avg_context"] == 100 and rows[0]["tokens"] == 100 + 2 + 100 + 4
    assert rows[0]["weighted_tokens"] == round(10 + 9 + 10 + 30 + 7 + 20)
    assert tu.main(["--projects-dir", str(root), "--by-hour"]) == 0
    out = capsys.readouterr().out
    assert "| Hour |" in out and "SECRET PROMPT TEXT" not in out
    assert tu.main(["--projects-dir", str(root), "--by-hour", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["by_hour"]) == 2
    assert tu.main(["--projects-dir", str(root)]) == 0
    assert "| Hour |" not in capsys.readouterr().out
