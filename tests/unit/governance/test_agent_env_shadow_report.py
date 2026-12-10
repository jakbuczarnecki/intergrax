# © Artur Czarnecki. All rights reserved.
"""Shadow comparison report, replay and scripted scenarios: synthetic logs and transcripts only."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
from scripts.dev import agent_env_shadow_replay as replay
from scripts.dev import agent_env_shadow_report as report
from scripts.dev import agent_env_shadow_scenarios as scen


def _line(old: str = "allow", new: str = "allow", reason: str = "wait: live waits", **extra: object) -> dict:
    return {
        "time": 1.0,
        "session": "s",
        "goal": "g",
        "old": old,
        "new": new,
        "agree": old == new,
        "reason": reason,
        **extra,
    }


def _write(path: Path, lines: list[dict]) -> Path:
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return path


def test_events_are_tagged_with_source_and_counted(tmp_path: Path) -> None:
    log = _write(tmp_path / "a.jsonl", [_line(), _line("block", "allow", "continue: ready item", label="x#0")])
    events = report.load_log("live", log)
    rep = report.build(events, {}, {})
    assert {e["source"] for e in events} == {"live"}
    assert rep["per_source"]["live"] | {"skipped": {}} == {
        "events": 2, "compared": 2, "agree": 1, "diverge": 1, "direct": 0, "skipped": {},
    }  # fmt: skip


def test_direct_events_are_never_compared() -> None:
    event = {
        **_line("n/a", "n/a", "continue: ready item", kind="direct", row="running"),
        "source": "scripted",
        "id": "i",
    }
    rep = report.build([event], {}, {})
    assert rep["per_source"]["scripted"]["compared"] == 0 and rep["divergences"] == []
    assert rep["rows"]["running"] == 1 and rep["decisions"]["continue"] == 1


def test_divergence_is_unexplained_without_a_reviewed_entry_and_never_auto_explained() -> None:
    event = {**_line("block", "allow", "continue: ready item", label="seq/1#0"), "source": "scripted", "id": "abc"}
    rep = report.build([event], {}, {})
    assert rep["unexplained"] == ["abc"] and rep["ok"] is False
    by_id = report.build([event], {"abc": {"class": "design-difference", "text": "why"}}, {})
    by_group = report.build([event], {report.group_key("scripted", event): {"class": "c", "text": "why"}}, {})
    empty = report.build([event], {"abc": {"class": "c", "text": "  "}}, {})
    assert by_id["unexplained"] == [] and by_group["unexplained"] == [] and empty["unexplained"] == ["abc"]


def test_group_key_ignores_index_variant_and_replay_time() -> None:
    a = _line("block", "allow", "r", label="ready-open2-v2/plain#3")
    b = _line("block", "allow", "r", label="ready-open2/plain#0")
    assert report.group_key("scripted", a) == report.group_key("scripted", b)
    c = _line("block", "allow", "r", label="PLAN.md@abc 2026-12-08T05:21:52Z")
    assert report.group_key("replay", c).endswith("|PLAN.md")


def test_row_is_inferred_from_the_reason_and_explicit_row_wins() -> None:
    assert report.infer_row(_line(reason="continue: ready item")) == "ready"
    assert report.infer_row(_line(reason="escalate: Operator decision")) == "waiting"
    assert report.infer_row(_line(reason="escalate: no ready item, no live wait: s2:blocked")) == "blocked"
    assert report.infer_row(_line(reason="escalate: no ready item, no live wait: a:failed")) == "failed"
    assert report.infer_row(_line(reason="escalate: item a: unknown dependency x")) == "invalid-dependencies"
    assert report.infer_row(_line(reason="wait: live waits", row="running")) == "running"


def test_quotas_and_exit_code(tmp_path: Path) -> None:
    lines = [_line(reason="continue: ready item", model="sonnet")] * 5
    log = _write(tmp_path / "a.jsonl", lines)
    rep = report.build(report.load_log("live", log), {}, {})
    assert "live" in rep["unmet"] and "total" in rep["unmet"] and "model:fable" in rep["unmet"]
    assert rep["quotas"]["row:ready"]["met"] and not rep["quotas"]["row:running"]["met"]
    out = tmp_path / "out"
    code = report.main(["--log", f"live={log}", "--out", str(out)])
    assert code == 1 and (out / "report.md").is_file() and json.loads((out / "report.json").read_text())["ok"] is False


def test_all_quotas_met_exit_zero(tmp_path: Path) -> None:
    events = []
    for row in report.ROWS:
        events += [_line(reason="x", row=row, kind="direct", model="sonnet")] * 5
    for dec in report.DECISIONS:
        events += [_line(reason=f"{dec}: y", kind="direct", model="fable")] * 5
    events += [_line(reason="wait: live waits")] * 160
    live = _write(tmp_path / "live.jsonl", [_line()] * 60)
    scripted = _write(tmp_path / "scripted.jsonl", events)
    assert report.main(["--log", f"live={live}", "--log", f"scripted={scripted}"]) == 0


# --- replay ---------------------------------------------------------------------------------------------------------


def _git(repo: Path, *args: str, env: dict | None = None) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, env=env)


def _commit(repo: Path, name: str, text: str, when: int) -> None:
    plan = repo / "agent-env" / "plans" / name
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    env = {**os.environ, "GIT_AUTHOR_DATE": f"{when} +0000", "GIT_COMMITTER_DATE": f"{when} +0000"}
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "plan", env=env)


def _transcript(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _start(ts: str, plan: str) -> dict:
    cmd = f"python scripts/hooks/igx_stop_guard.py start agent-env/plans/{plan}"
    return {
        "type": "assistant",
        "timestamp": ts,
        "cwd": "x",
        "message": {"content": [{"type": "tool_use", "input": {"command": cmd}}]},
    }


def _stop(ts: str, errors: list[str] | None = None) -> dict:
    return {"type": "system", "subtype": "stop_hook_summary", "timestamp": ts, "cwd": "x", "hookErrors": errors or []}


def test_stream_events_reads_start_stop_and_feedback(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    _transcript(
        path, [_start("2026-12-01T00:00:00Z", "p.md"), _stop("2026-12-01T00:01:00Z", ["Open plan step: a. Continue"])]
    )
    kinds = [(e[0], e[2]) for e in replay.stream_events(path)]
    assert kinds == [("start", "agent-env/plans/p.md"), ("stop", "Open plan step: a. Continue")]


def test_replay_accepts_verified_states_and_skips_everything_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IGX_GOAL_MODE", "shadow")  # package C: the default mode is on; the replay compares shadow
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    t0 = 1_700_000_000
    _commit(repo, "ok.md", "# p\n\n- [x] one\n- [ ] two\n", t0)
    _git(repo, "checkout", "-q", "--orphan", "other")  # the same file state on a second branch, later in time
    _commit(repo, "ok.md", "# p\n\n- [x] one\n- [ ] two\n", t0 + 1000)
    _commit(repo, "fb.md", "# p\n\n- [ ] alpha step\n- [ ] beta\n", t0)
    _commit(repo, "mv.md", "# p\n\n- [ ] a\n", t0)
    _commit(repo, "mv.md", "# p\n\n- [x] a\n", t0 + 1000)
    tr = tmp_path / "tr"
    tr.mkdir()

    def iso(seconds: int) -> str:
        return datetime.fromtimestamp(t0 + seconds, UTC).isoformat()

    fb = "Open plan step: alpha step. Continue; a step waiting"
    _transcript(tr / "a.jsonl", [
        _start(iso(10), "ok.md"), _stop(iso(500)),  # allowed, state stable: replayed
        _start(iso(600), "mv.md"), _stop(iso(700)),  # plan changed around the event: skipped
        _start(iso(800), "fb.md"), _stop(iso(900), [fb]),  # replayed
        _stop(iso(950), ["Open plan step: zzz. Continue; x"]),  # feedback names another step: skipped
        _start(iso(960), "gone.md"), _stop(iso(970)),  # plan not in git: skipped
        _stop(iso(980), ["PR #1: no 'OPERATOR MERGE READY' from the merge guard"]),  # not the plan guard
    ])  # fmt: skip
    (tr / "b.jsonl").write_text(json.dumps(_stop(iso(5))) + "\n", encoding="utf-8")  # no plan identity
    out = tmp_path / "out"
    result = replay.run(tr, out, repo)
    assert result["recorded"] == 7 and result["replayed"] == 2
    assert result["skipped"]["plan-changed-around-event"] == 1
    assert result["skipped"]["plan-not-in-git-before-event"] == 1
    assert result["skipped"]["feedback-step-matches-no-candidate"] == 1
    assert result["skipped"]["block-not-from-plan-guard"] == 1 and result["skipped"]["no-plan-identity"] == 1
    lines = [json.loads(x) for x in (out / "shadow-replay.jsonl").read_text().splitlines()]
    assert [x["old"] for x in lines] == ["allow", "block"] and lines[1]["new"] == "block" and lines[1]["agree"]
    # the replay wrote only below its own scratch checkout
    assert (out / "scratch" / ".git").is_dir() and (out / "scratch" / replay_log()).is_file()


def replay_log() -> Path:
    from scripts.hooks import igx_reconcile as rc

    return rc.LOG


# --- scripted scenarios ---------------------------------------------------------------------------------------------


def test_direct_cases_cover_every_state_table_row_at_least_five_times() -> None:
    lines = scen.run_direct()
    rows = {r: sum(x["row"] == r for x in lines) for r in report.ROWS}
    assert all(v >= 5 for v in rows.values()), rows
    outcomes = {x["reason"].split(":")[0] for x in lines}
    assert {"continue", "wait", "escalate", "verify-goal", "close"} <= outcomes
    assert all(x["kind"] == "direct" and x["old"] == "n/a" for x in lines)


def test_scripted_hook_call_logs_only_in_the_scratch_repository(tmp_path: Path) -> None:
    root = tmp_path / "scratch"
    scen.scratch_repo(root)
    scen.prepare(root, scen.OPEN2)
    scen.fire(root, scen.MESSAGES["plain"])
    lines = scen.log_lines(root)
    assert len(lines) == 1 and json.loads(lines[0])["old"] == "block" and json.loads(lines[0])["new"] == "block"
    assert (root / ".git" / "igx-goals-shadow").is_dir()
