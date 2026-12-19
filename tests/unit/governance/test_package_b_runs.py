# © Artur Czarnecki. All rights reserved.
"""Package B3: the bounded claude runner, duplicate protection, review reuse end to end, the publish time limit."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts.governance import agent_merge as am
from scripts.governance.igx_gov import publish_run as pub
from scripts.governance.igx_gov import review_run
from tests.unit.governance.test_agent_merge_guard import MERGER, review_body
from tests.unit.governance.test_publish_delegation import ELEVATED, HEAD, GitHub
from tests.unit.governance.test_review_run import SHA, Env, ctx_of, run_review

PROMPT_ARGV = ["claude", "-p", "prompt", "--model", "sonnet"]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(am.session_identity, "account_home", lambda: home)
    monkeypatch.setattr(am, "self_check", lambda run, root=am.REPO: [])
    return home


@pytest.fixture
def proof_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The main checkout's ``.tmp/proof/review`` as ``review_run`` (via main_repo) and the guard both see it."""
    root = tmp_path / "repo" / ".tmp" / "proof" / "review"
    monkeypatch.setattr(am, "review_proof_root", lambda *a, **k: root)
    monkeypatch.setattr(review_run, "resolve_claude", lambda: "claude-native")
    return root


# --- the command and the files of the bounded runner -----------------------------------------------------------------


def test_bounded_command_wraps_claude_with_a_limit_a_dir_and_rerun(tmp_path: Path) -> None:
    command = review_run.bounded_command("review-7-aaaaaaaa", 900.0, PROMPT_ARGV, tmp_path / "t", "claude-native")
    assert command[1] == str(review_run.BOUNDED) and command[2] == "run"
    assert command[command.index("--name") + 1] == "review-7-aaaaaaaa"
    assert command[command.index("--limit") + 1] == "900.0"
    assert command[command.index("--dir") + 1] == str(tmp_path / "t")
    assert "--rerun" in command
    assert command[command.index("--") + 1 :] == ["claude-native", *PROMPT_ARGV[1:]]


def test_the_task_directory_is_under_dot_tmp_never_in_the_working_directory(
    tmp_path: Path, proof_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks = tmp_path / "repo" / ".tmp" / "bounded"
    assert review_run.bounded_dir() == tasks
    cwd = tmp_path / "ctx"
    cwd.mkdir()
    seen: list[list[str]] = []

    def fake_run(command: list[str], **kw: object) -> SimpleNamespace:
        seen.append(command)
        tasks.mkdir(parents=True, exist_ok=True)
        (tasks / "n.log").write_text('noise\n{"session_id": "s"}\n', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="igx_bounded: done\n", stderr="")

    monkeypatch.setattr(review_run.subprocess, "run", fake_run)
    assert review_run.bounded_claude("n", 60.0)(PROMPT_ARGV, cwd)[0] == 0
    assert seen[0][seen[0].index("--dir") + 1] == str(tasks)
    assert list(cwd.iterdir()) == []  # nothing is left in the directory a run works in


def test_the_result_json_is_the_last_object_line_of_the_combined_log() -> None:
    log = 'warning: x\n{"partial": 1}\nmore noise\n  {"session_id": "s", "result": "ok"}\ntrailing text\n'
    assert json.loads(review_run.result_line(log)) == {"session_id": "s", "result": "ok"}
    assert review_run.result_line("no json here") == "no json here"


def test_bounded_claude_returns_the_parsed_result_and_the_exit_code(
    tmp_path: Path, proof_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks = review_run.bounded_dir()
    tasks.mkdir(parents=True)
    (tasks / "n.log").write_text('x\n{"session_id": "s"}\n', encoding="utf-8")
    monkeypatch.setattr(
        review_run.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=124, stdout="", stderr="limit")
    )
    assert review_run.bounded_claude("n", 60.0)(PROMPT_ARGV, tmp_path) == (124, '{"session_id": "s"}', "limit")


@pytest.mark.parametrize("code", [review_run.WRAPPER_RUNNING, review_run.WRAPPER_HAS_RESULT])
def test_a_wrapper_refusal_never_reads_a_stale_log(
    tmp_path: Path, proof_root: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    tasks = review_run.bounded_dir()
    tasks.mkdir(parents=True)
    (tasks / "n.log").write_text('{"session_id": "OLD", "result": "VERDICT: PASS"}\n', encoding="utf-8")
    monkeypatch.setattr(
        review_run.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=code, stdout="n: running", stderr="")
    )
    got = review_run.bounded_claude("n", 60.0)(PROMPT_ARGV, tmp_path)
    assert got == (code, "", "n: running")


def test_bounded_busy_asks_the_wrapper_for_a_live_run_of_that_name(
    proof_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listing = [{"name": "review-7-aaaaaaaa", "alive": True}, {"name": "review-7-bbbbbbbb", "alive": False}]
    calls: list[list[str]] = []

    def fake_run(command: list[str], **kw: object) -> SimpleNamespace:
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout=json.dumps(listing), stderr="")

    monkeypatch.setattr(review_run.subprocess, "run", fake_run)
    assert review_run.bounded_busy("review-7-aaaaaaaa") is True
    assert review_run.bounded_busy("review-7-bbbbbbbb") is False  # finished
    assert review_run.bounded_busy("review-8-aaaaaaaa") is False  # another PR
    assert calls[0][2] == "status" and "--json" in calls[0]
    monkeypatch.setattr(
        review_run.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="not json", stderr="")
    )
    assert review_run.bounded_busy("review-7-aaaaaaaa") is False


# --- duplicate protection and reuse end to end -----------------------------------------------------------------------


def test_a_second_run_for_the_same_pr_and_sha_is_refused_before_anything_is_removed(
    tmp_path: Path, home: Path, proof_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = Env(tmp_path, home)
    ctx = ctx_of(env)
    (ctx / "tree").mkdir(parents=True)  # the live run's worktree
    proof = proof_root / f"7-{SHA[:8]}"
    proof.mkdir(parents=True)
    (proof / "result.json").write_text("first", encoding="utf-8")
    assert run_review(env, [], busy=lambda: True) == am.EXIT_FAIL
    assert "already running" in capsys.readouterr().err
    assert env.claude_calls == [] and (ctx / "tree").is_dir()
    assert not any(c[:3] == ["git", "worktree", "remove"] for c in env.calls)
    assert (proof / "result.json").read_text(encoding="utf-8") == "first"


def test_a_wrapper_refusal_does_not_overwrite_the_other_runs_result(
    tmp_path: Path, home: Path, proof_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = Env(tmp_path, home)
    proof = proof_root / f"7-{SHA[:8]}"
    proof.mkdir(parents=True)
    (proof / "result.json").write_text("first", encoding="utf-8")
    env.claude = lambda argv, cwd: (review_run.WRAPPER_RUNNING, "", "review-7: running")  # type: ignore[method-assign]
    assert run_review(env, []) == am.EXIT_TOOL
    assert "running" in capsys.readouterr().err
    assert (proof / "result.json").read_text(encoding="utf-8") == "first"


def test_review_run_writes_the_record_c4_requires_and_a_finished_pass_is_reused(
    tmp_path: Path, home: Path, proof_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = Env(tmp_path, home)
    records: list = []
    assert run_review(env, records) == 0 and len(env.claude_calls) == 1
    reviewer = records[0][2]
    record, problem = am.load_review_record(7, SHA, reviewer, proof_root)
    assert (
        problem is None and record is not None and record["implementer_sessions"] == [str(env.pr["body"]).split()[-1]]
    )

    # C4 of the guard accepts exactly this reviewer, with the transcript and the record review-run produced.
    body = review_body(reviewer=reviewer)
    verdict = am.Verdict()
    am.check_review(lambda cmd: (0, "", ""), SHA, body, MERGER, verdict, 7)
    assert verdict.errors == []

    # The same head SHA again: the PASS is reused, no worktree, no claude session.
    env.pr["body"] = body
    capsys.readouterr()
    assert run_review(env, []) == 0
    assert "[REUSED]" in capsys.readouterr().out and len(env.claude_calls) == 1


def test_a_different_sha_is_a_new_run(
    tmp_path: Path, home: Path, proof_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names: list[str] = []
    monkeypatch.setattr(
        review_run, "bounded_claude", lambda name, *a: names.append(name) or (lambda argv, cwd: (0, "", ""))
    )
    monkeypatch.setattr(review_run, "review_run", lambda *a, **k: 0)
    review_run.main(["--pr", "7", "--sha", "a" * 40])
    review_run.main(["--pr", "7", "--sha", "b" * 40])
    assert names == ["review-7-aaaaaaaa", "review-7-bbbbbbbb"]


# --- the wiring of both main() functions ----------------------------------------------------------------------------


def test_review_main_wraps_the_default_runner_and_leaves_a_given_one(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel: Callable[..., tuple[int, str, str]] = lambda argv, cwd: (0, "", "")  # noqa: E731
    made: list[str] = []
    given: dict[str, object] = {}
    monkeypatch.setattr(review_run, "bounded_claude", lambda name, *a: made.append(name) or sentinel)
    monkeypatch.setattr(review_run, "bounded_busy", lambda name: name == "review-7-aaaaaaaa")
    monkeypatch.setattr(review_run, "review_run", lambda run, number, sha, **kw: given.update(kw, number=number) or 0)
    assert review_run.main(["--pr", "7", "--sha", SHA]) == 0
    assert made == ["review-7-aaaaaaaa"] and given["claude"] is sentinel and given["number"] == 7
    assert callable(given["busy"]) and given["busy"]() is True  # type: ignore[operator]
    own = lambda argv, cwd: (0, "", "")  # noqa: E731
    made.clear()
    review_run.main(["--pr", "7", "--sha", SHA], claude=own)
    assert made == [] and given["claude"] is own


def test_publish_main_wraps_the_default_runner_with_the_publication_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel: Callable[..., tuple[int, str, str]] = lambda argv, cwd: (0, "", "")  # noqa: E731
    made: list[tuple[str, float]] = []
    given: dict[str, object] = {}
    monkeypatch.setattr(pub, "bounded_claude", lambda name, limit: made.append((name, limit)) or sentinel)
    monkeypatch.setattr(pub, "publish_run", lambda run, number, sha, **kw: given.update(kw) or 0)
    assert pub.main(["--pr", "42", "--sha", HEAD]) == 0
    assert made == [(f"publish-42-{HEAD[:8]}", pub.PUBLISH_LIMIT_S)] and given["claude"] is sentinel


# --- the publication time limit -------------------------------------------------------------------------------------


def test_a_time_limit_without_a_merge_says_run_again(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runner = GitHub(tmp_path, pr={"files": ELEVATED})
    claude = lambda argv, cwd: (pub.TIMEOUT_EXIT, "", "")  # noqa: E731
    assert pub.publish_run(runner, 42, HEAD, claude=claude) == am.EXIT_FAIL
    err = capsys.readouterr().err
    assert "hit its time limit" in err and "run publish-run again" in err
    assert not runner.merges()


def test_a_time_limit_after_the_guard_merged_is_still_a_publication(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = GitHub(tmp_path, pr={"files": ELEVATED})

    def claude(argv: Sequence[str], cwd: Path) -> tuple[int, str, str]:
        runner.calls.append(["gh", "pr", "merge", "42"])  # the guard merged just before the limit
        return pub.TIMEOUT_EXIT, "", ""

    assert pub.publish_run(runner, 42, HEAD, claude=claude, output=lambda session, command: "") == am.EXIT_OK
    assert "[PUBLISHED]" in capsys.readouterr().out


def test_the_publish_prompt_names_the_wait_the_command_carries() -> None:
    command = am.publish_command(42, HEAD, "cli_x")
    assert command in am.render_publish_prompt(42, HEAD, "cli_x")
