# © Artur Czarnecki. All rights reserved.
"""Headless C4 reviewer: fixed prompt, transcript proof (``headless_review_error``) and ``igx_gov review-run``."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts.governance import agent_merge as am
from scripts.governance.igx_gov import review_run

UUID = "0b8f6c1e-2d3a-4f5b-8c7d-9e0a1b2c3d4e"
SESSION = f"cli_{UUID}"
SHA = "a" * 40
TICKET = "governance/tickets/T-IGX-900-A.md"


def _record(kind: str, content: object, uuid: str = UUID) -> dict:
    return {"type": kind, "sessionId": uuid, "message": {"content": content}}


def transcript(
    *,
    prompt: str | None = None,
    verdict: str = f"VERDICT: PASS {SHA}",
    tool: str = "Read",
    session_id: str = UUID,
) -> list[dict]:
    text = f"No blocking findings.\n\n{verdict}\n"
    return [
        _record("user", prompt if prompt is not None else am.render_review_prompt(7, SHA, TICKET)),
        _record("assistant", [{"type": "tool_use", "name": tool, "input": {}}]),
        _record("user", [{"type": "tool_result", "content": "x"}]),
        _record("assistant", [{"type": "text", "text": text}], session_id),
    ]


def write_transcript(home: Path, records: list[dict], uuid: str = UUID, folder: str = "proj") -> Path:
    path = home / ".claude" / "projects" / folder / f"{uuid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def error(home: Path, session: str = SESSION) -> str | None:
    return am.headless_review_error(session, 7, SHA, TICKET, home)


def test_prompt_is_deterministic_and_binds_pr_sha_ticket() -> None:
    prompt = am.render_review_prompt(7, SHA, TICKET)
    assert prompt == am.render_review_prompt(7, SHA, TICKET)
    assert "PR #7" in prompt and SHA in prompt and TICKET in prompt
    assert f"VERDICT: PASS {SHA}" in prompt and "VERDICT: FAIL" in prompt
    assert not re.search(r"[A-Za-z]:[\\/]", prompt)
    assert am.render_review_prompt(8, SHA, TICKET) != prompt


def test_valid_transcript_passes(tmp_path: Path) -> None:
    write_transcript(tmp_path, transcript())
    assert error(tmp_path) is None


def test_failures_are_closed(tmp_path: Path) -> None:
    assert error(tmp_path, f"local_{UUID}")  # not a cli_ id
    assert error(tmp_path)  # no transcript
    write_transcript(tmp_path, transcript(), folder="a")
    write_transcript(tmp_path, transcript(), folder="b")
    assert "exactly one" in (error(tmp_path) or "")  # two files


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"prompt": "do anything"}, "fixed review prompt"),
        ({"tool": "Bash"}, "tool"),
        ({"verdict": "VERDICT: FAIL"}, "verdict"),
        ({"verdict": f"VERDICT: PASS {'c' * 40}"}, "verdict"),
        ({"session_id": "other"}, "another session"),
    ],
)
def test_transcript_rejections(tmp_path: Path, kwargs: dict, needle: str) -> None:
    write_transcript(tmp_path, transcript(**kwargs))
    assert needle in (error(tmp_path) or "")


def test_malformed_transcript_and_missing_text(tmp_path: Path) -> None:
    path = write_transcript(tmp_path, transcript())
    path.write_text("{not json\n", encoding="utf-8")
    assert "malformed" in (error(tmp_path) or "")
    write_transcript(tmp_path, transcript()[:3])
    assert "no assistant text" in (error(tmp_path) or "")


def test_wrong_pr_number_is_rejected(tmp_path: Path) -> None:
    write_transcript(tmp_path, transcript())
    assert am.headless_review_error(SESSION, 8, SHA, TICKET, tmp_path)


def test_cli_session_re_is_uuid4_only() -> None:
    assert am.CLI_SESSION_RE.match(SESSION)
    assert not am.CLI_SESSION_RE.match(f"cli_{UUID.replace('-4f5b', '-1f5b')}")
    assert not am.CLI_SESSION_RE.match(UUID)


class Env:
    """Scripted git/gh runner and a fake ``claude``; no process is started."""

    def __init__(self, tmp_path: Path, home: Path, *, body: str | None = None, verdict: str | None = None) -> None:
        self.repo = tmp_path / "repo"
        self.repo.mkdir()
        self.home: Path = home
        self.calls: list[list[str]] = []
        self.claude_calls: list[tuple[list[str], Path]] = []
        self.verdict = verdict or f"VERDICT: PASS {SHA}"
        self.fail_claude = False
        self.fail_stdout = ""
        self.pr = {
            "number": 7,
            "state": "OPEN",
            "headRefOid": SHA,
            "headRefName": "igx/x",
            "baseRefName": "development",
            "body": body if body is not None else f"x\n\nRef: {TICKET}\n",
        }

    def __call__(self, cmd: Sequence[str], env: object = None) -> tuple[int, str, str]:
        cmd = list(cmd)
        self.calls.append(cmd)
        if cmd[:3] == ["gh", "pr", "view"]:
            return 0, json.dumps(self.pr), ""
        if "--git-common-dir" in cmd:
            return 0, f"{self.repo / '.git'}\n", ""
        if cmd[:2] == ["git", "merge-base"]:
            return 0, f"{'d' * 40}\n", ""
        if cmd[:2] == ["git", "diff"]:
            return 0, "diff text\n", ""
        if cmd[:2] == ["git", "show"]:
            return 0, "# ticket\n", ""
        return 0, "", ""

    def claude(self, argv: Sequence[str], cwd: Path) -> tuple[int, str, str]:
        self.claude_calls.append((list(argv), cwd))
        if self.fail_claude:
            return 1, self.fail_stdout, "boom"
        uuid = argv[argv.index("--session-id") + 1]
        records = [json.loads(json.dumps(r).replace(UUID, uuid)) for r in transcript(verdict=self.verdict)]
        records[0]["message"]["content"] = argv[2]
        write_transcript(self.home, records, uuid)
        out = {"session_id": uuid, "is_error": False, "result": f"ok\n{self.verdict}", "total_cost_usd": 0.1}
        return 0, json.dumps(out), ""


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(am.ticket_approval_mod, "account_home", lambda: home)
    monkeypatch.setattr(am, "self_check", lambda run, root=am.REPO: [])
    return home


def run_review(env: Env, records: list, **kw: object) -> int:
    def fake_record(run: object, number: int, ticket: str, sha: str, session: str, state: object, dry: bool) -> int:
        records.append((number, ticket, sha, session))
        return 0

    return review_run.review_run(env, 7, TICKET, SHA, claude=env.claude, record=fake_record, **kw)  # type: ignore[arg-type]


def ctx_of(env: Env) -> Path:
    return env.repo.parent / "_wt" / "repo" / f"review-7-{SHA[:8]}"


def test_pass_records_the_cli_session_and_removes_the_worktree(tmp_path: Path, home: Path) -> None:
    env: Env = Env(tmp_path, home)
    records: list = []
    assert run_review(env, records) == 0
    argv, cwd = env.claude_calls[0]
    assert cwd == ctx_of(env)
    for flag in ("--restricted", "--strict-mcp-config"):
        assert flag in argv
    assert argv[argv.index("--tools") + 1] == "Glob,Grep,Read"
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--max-budget-usd") + 1] == "2.0"
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert re.fullmatch(r"[0-9a-f-]{36}", argv[argv.index("--session-id") + 1])
    assert argv[2] == am.render_review_prompt(7, SHA, TICKET)
    assert len(records) == 1 and records[0][3].startswith("cli_") and records[0][2] == SHA
    assert (env.repo / ".tmp" / "proof" / "review" / f"7-{SHA[:8]}" / "result.json").is_file()
    assert any(c[:4] == ["git", "worktree", "add", "--detach"] for c in env.calls)
    assert any(c[:3] == ["git", "worktree", "remove"] for c in env.calls)
    assert not ctx_of(env).exists()


def test_fail_verdict_exits_2_without_recording(tmp_path: Path, home: Path, capsys: pytest.CaptureFixture) -> None:
    env = Env(tmp_path, home, verdict="VERDICT: FAIL")
    records: list = []
    assert run_review(env, records) == am.EXIT_FAIL
    assert records == [] and "findings:" in capsys.readouterr().err
    assert any(c[:3] == ["git", "worktree", "remove"] for c in env.calls)


def test_pr_body_ref_mismatch_refuses_before_any_claude_run(tmp_path: Path, home: Path) -> None:
    env = Env(tmp_path, home, body="no ref")
    records: list = []
    assert run_review(env, records) == am.EXIT_FAIL
    assert env.claude_calls == [] and records == []


def test_keep_leaves_the_worktree_directory(tmp_path: Path, home: Path) -> None:
    env = Env(tmp_path, home)
    records: list = []
    assert run_review(env, records, keep=True) == 0
    assert ctx_of(env).is_dir()
    assert not any(c[:3] == ["git", "worktree", "remove"] for c in env.calls)


def test_claude_failure_is_a_tool_error_and_cleans_up(tmp_path: Path, home: Path) -> None:
    env = Env(tmp_path, home)
    env.fail_claude = True
    records: list = []
    assert run_review(env, records) == am.EXIT_TOOL and records == []
    assert not ctx_of(env).exists()


def test_claude_failure_reports_the_result_from_stdout(
    tmp_path: Path, home: Path, capsys: pytest.CaptureFixture
) -> None:
    env = Env(tmp_path, home)
    env.fail_claude = True
    env.fail_stdout = json.dumps({"is_error": True, "result": "Not logged in " + "x" * 400})
    assert run_review(env, []) == am.EXIT_TOOL
    err = capsys.readouterr().err
    assert "claude exited 1: boom" in err and "Not logged in" in err and "x" * 301 not in err


def _which(monkeypatch: pytest.MonkeyPatch, found: str | None, os_name: str = "nt") -> None:
    # Only review_run's view of the platform: patching the global os.name breaks pathlib on the other platform.
    monkeypatch.setattr(review_run, "os", SimpleNamespace(name=os_name))
    monkeypatch.setattr(review_run.shutil, "which", lambda name: found if name == "claude" else None)


def test_resolve_claude_cmd_shim_uses_native_exe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exe = tmp_path / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("", encoding="utf-8")
    _which(monkeypatch, str(tmp_path / "claude.CMD"))
    assert review_run.resolve_claude() == str(exe)


def test_resolve_claude_cmd_shim_without_exe_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _which(monkeypatch, str(tmp_path / "claude.cmd"))
    with pytest.raises(am.ToolError, match="script shim"):
        review_run.resolve_claude()


def test_resolve_claude_plain_exe_returned_as_is(monkeypatch: pytest.MonkeyPatch) -> None:
    _which(monkeypatch, "/usr/bin/claude", os_name="posix")
    assert review_run.resolve_claude() == "/usr/bin/claude"


def test_resolve_claude_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    _which(monkeypatch, None)
    with pytest.raises(am.ToolError, match="not found"):
        review_run.resolve_claude()
