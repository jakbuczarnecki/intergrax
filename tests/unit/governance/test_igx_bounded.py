# © Artur Czarnecki. All rights reserved.
"""Bounded command wrapper: one end state per command, no duplicates, no lost results, real state after a restart."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from scripts.hooks import igx_bounded as bounded
from scripts.hooks import igx_compact_pointer as pointer
from scripts.hooks import igx_stop_guard as stop_guard

SCRIPT = Path(bounded.__file__)


def _py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def _record(directory: Path, name: str) -> dict:
    return json.loads((directory / f"{name}.task.json").read_text(encoding="utf-8"))


def _wait_for(predicate, seconds: float = 20.0) -> bool:  # noqa: ANN001 - test helper
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def test_success_and_error_are_recorded_with_the_exit_code(tmp_path: Path) -> None:
    assert bounded.run("ok", 30, _py("print('hello')"), tmp_path, rerun=False) == 0
    assert bounded.run("bad", 30, _py("import sys; sys.exit(7)"), tmp_path, rerun=False) == 7
    assert (_record(tmp_path, "ok")["state"], _record(tmp_path, "ok")["exit_code"]) == ("success", 0)
    assert (_record(tmp_path, "bad")["state"], _record(tmp_path, "bad")["exit_code"]) == ("error", 7)
    assert "hello" in (tmp_path / "ok.log").read_text(encoding="utf-8")


def test_a_hung_command_ends_as_timeout_with_its_children_gone(tmp_path: Path) -> None:
    marker = tmp_path / "child.pid"
    code = (
        "import subprocess, sys, time, pathlib\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        f"pathlib.Path(r'{marker}').write_text(str(child.pid))\n"
        "time.sleep(600)\n"
    )
    began = time.monotonic()
    assert bounded.run("hang", 10, _py(code), tmp_path, rerun=False) == bounded.EXIT_TIMEOUT
    assert time.monotonic() - began < 30
    assert _record(tmp_path, "hang")["state"] == "timeout"
    child = int(marker.read_text())
    assert _wait_for(lambda: bounded._started_at(child) is None), "the grandchild outlived the timeout"  # noqa: SLF001


def test_a_command_that_cannot_start_is_an_error_not_a_wait(tmp_path: Path) -> None:
    assert bounded.run("none", 5, ["igx-no-such-program-xyz"], tmp_path, rerun=False) == bounded.EXIT_NOT_STARTED
    assert _record(tmp_path, "none")["state"] == "error"


def test_a_finished_result_is_kept_unless_rerun_is_asked(tmp_path: Path) -> None:
    assert bounded.run("once", 30, _py("import sys; sys.exit(5)"), tmp_path, rerun=False) == 5
    assert bounded.run("once", 30, _py("print('again')"), tmp_path, rerun=False) == bounded.EXIT_HAS_RESULT
    assert _record(tmp_path, "once")["exit_code"] == 5
    assert bounded.run("once", 30, _py("print('again')"), tmp_path, rerun=True) == 0
    assert json.loads((tmp_path / "once.prev.json").read_text(encoding="utf-8"))["exit_code"] == 5


def test_a_running_name_is_not_started_twice_and_a_killed_wrapper_reads_as_cancelled(tmp_path: Path) -> None:
    marker = tmp_path / "child.pid"
    code = f"import os, time, pathlib; pathlib.Path(r'{marker}').write_text(str(os.getpid())); time.sleep(600)"
    wrapper = subprocess.Popen(  # noqa: S603
        [
            sys.executable,
            str(SCRIPT),
            "run",
            "--name",
            "live",
            "--limit",
            "600",
            "--dir",
            str(tmp_path),
            "--",
            *_py(code),
        ]
    )
    try:
        assert _wait_for(marker.is_file)
        assert _record(tmp_path, "live")["state"] == "running"
        assert bounded.run("live", 30, _py("print(1)"), tmp_path, rerun=True) == bounded.EXIT_RUNNING
        assert [r["state"] for r in bounded.snapshot(tmp_path)] == ["running"]
    finally:
        wrapper.kill()  # what a session restart or a task stop does to the wrapper
        wrapper.wait()
    child = int(marker.read_text())
    assert [r["state"] for r in bounded.records(tmp_path)] == ["cancelled"]
    assert _wait_for(lambda: bounded._started_at(child) is None), "the command outlived its wrapper"  # noqa: SLF001
    assert bounded.run("live", 30, _py("print(1)"), tmp_path, rerun=True) == 0


def test_cancel_ends_the_tree_and_the_state_is_cancelled(tmp_path: Path) -> None:
    wrapper = subprocess.Popen(  # noqa: S603
        [sys.executable, str(SCRIPT), "run", "--name", "c", "--limit", "600", "--dir", str(tmp_path), "--"]
        + _py("import time; time.sleep(600)")
    )
    assert _wait_for(lambda: (tmp_path / "c.task.json").is_file() and _record(tmp_path, "c")["child_pid"])
    assert bounded.cancel("c", tmp_path) == 0
    wrapper.wait(timeout=30)
    assert _record(tmp_path, "c")["state"] == "cancelled"


def test_a_dead_record_never_ends_a_process_that_only_shares_its_pid(tmp_path: Path) -> None:
    bystander = subprocess.Popen(_py("import time; time.sleep(600)"))  # noqa: S603
    try:
        stale = {"name": "old", "state": "running", "pid": 0, "child_pid": bystander.pid, "child_started": 1.0}
        (tmp_path / "old.task.json").write_text(json.dumps(stale), encoding="utf-8")
        assert [r["state"] for r in bounded.records(tmp_path)] == ["cancelled"]
        assert bounded.cancel("old", tmp_path) == 0
        time.sleep(0.5)
        assert bystander.poll() is None, "a process that reused the pid was ended"
    finally:
        bystander.kill()
        bystander.wait()


def test_an_old_result_of_another_command_is_not_offered_as_this_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert bounded.run("unit", 30, _py("print(1)"), tmp_path, rerun=False) == 0
    capsys.readouterr()
    assert bounded.run("unit", 30, _py("print(2)"), tmp_path, rerun=False) == bounded.EXIT_HAS_RESULT
    assert "DIFFERENT command" in capsys.readouterr().err
    assert bounded.run("unit", 30, _py("print(1)"), tmp_path, rerun=False) == bounded.EXIT_HAS_RESULT
    err = capsys.readouterr().err
    assert "DIFFERENT" not in err and "ended" in err and "--rerun" in err


def test_a_second_starter_is_refused_while_the_first_holds_the_name(tmp_path: Path) -> None:
    (tmp_path / "twin.lock").write_text("", encoding="utf-8")
    assert bounded.run("twin", 30, _py("print(1)"), tmp_path, rerun=False) == bounded.EXIT_RUNNING
    assert not (tmp_path / "twin.task.json").exists()


def test_a_command_is_taken_only_after_the_separator(tmp_path: Path) -> None:
    # The Bash guard judges what follows `--`; the wrapper accepts a command in no other form.
    head = ["run", "--name", "sep", "--limit", "30", "--dir", str(tmp_path)]
    assert bounded.main([*head, *_py("print(1)")]) == 2
    assert not (tmp_path / "sep.task.json").exists()
    assert bounded.main([*head, "--", *_py("print(1)")]) == 0
    assert bounded.cancel("../sep", tmp_path) == 2


@pytest.mark.parametrize(
    "command",
    [
        ["git", "push", "origin", "development"],
        ["C:\\Program Files\\Git\\cmd\\git.exe", "push"],
        ["uv", "run", "gh", "pr", "merge", "1"],
        ["bash", "-c", "cd x && git push origin development"],
        ["pwsh", "-Command", "gh api repos/o/r/pulls/1/merge"],
        ["bash", "-c", "g''it push origin development"],
        ["cmd", "/c", "g^it push"],
    ],
)
def test_the_wrapper_never_runs_git_or_gh(tmp_path: Path, command: list[str]) -> None:
    assert bounded.run("vcs", 30, command, tmp_path, rerun=False) == 2
    assert not list(tmp_path.iterdir())


def test_limit_must_be_finite_and_positive(tmp_path: Path) -> None:
    assert bounded.run("x", 0, _py("print(1)"), tmp_path, rerun=False) == 2
    assert bounded.run("x", bounded.MAX_LIMIT_S + 1, _py("print(1)"), tmp_path, rerun=False) == 2


def test_a_failing_task_line_keeps_the_checkpoint_pointer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(cwd: Path, source: str) -> str:
        raise PermissionError("record is locked")

    monkeypatch.setattr(pointer, "task_state_for", boom)
    payload = {"source": "resume", "cwd": str(_repo(tmp_path))}
    assert pointer.with_task_state(payload) == pointer.handle(payload)


def _repo(tmp_path: Path) -> Path:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/feat/x\n", encoding="utf-8")
    return tmp_path


def _context(out: dict | None) -> str:
    return out["hookSpecificOutput"]["additionalContext"] if out else ""  # type: ignore[index]


def test_restart_compaction_and_other_starts_are_told_apart(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    tasks = root / bounded.TASK_DIR
    assert bounded.run("done", 30, _py("print(1)"), tasks, rerun=False) == 0
    dead = {"name": "lost", "state": "running", "pid": 0, "child_pid": 0, "limit_s": 60, "exit_code": None}
    (tasks / "lost.task.json").write_text(json.dumps(dead), encoding="utf-8")

    compact = _context(pointer.with_task_state({"source": "compact", "cwd": str(root)}))
    assert "still run" in compact and "lost: running" in compact
    assert _record(tasks, "lost")["state"] == "running"  # a compaction changes nothing

    resume = _context(pointer.with_task_state({"source": "resume", "cwd": str(root)}))
    assert "no longer run" in resume and "lost: cancelled" in resume and "done: success (exit 0," in resume
    assert _record(tasks, "done")["state"] == "success"  # a finished result survives the restart

    assert pointer.with_task_state({"source": "startup", "cwd": str(root)}) is None
    assert pointer.with_task_state({"source": "clear", "cwd": str(root)}) is None


def test_kill_switch_silences_the_recovery_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IGX_TOKEN_HOOKS", "0")
    assert pointer.with_task_state({"source": "resume", "cwd": str(_repo(tmp_path))}) is None


def _plan(tmp_path: Path, text: str) -> list[str]:
    plan = tmp_path / "plan.md"
    plan.write_text(text, encoding="utf-8")
    return stop_guard._open_unblocked(plan, stop_guard._steps_of(plan))  # noqa: SLF001


def test_only_a_named_blocked_dependency_holds_a_step_never_a_heading(tmp_path: Path) -> None:
    text = (
        "## Wave 1\n- [x] A done\n- [!] B long test - waiting: bg b1\n- [ ] C independent\n"
        "## Wave 2\n- [ ] D uses the test (after: B)\n- [ ] E report (after: D, C)\n- [ ] F independent of wave 1\n"
    )
    assert [step.split()[0] for step in _plan(tmp_path, text)] == ["C", "F"]
    reopened = text.replace("- [!] B long test - waiting: bg b1", "- [x] B long test")
    assert [step.split()[0] for step in _plan(tmp_path, reopened)] == ["C", "D", "E", "F"]


def test_open_or_unknown_dependencies_and_cycles_never_excuse_a_step(tmp_path: Path) -> None:
    text = "- [ ] A first\n- [ ] B (after: A)\n- [ ] C (after: Z)\n- [ ] D (after: E)\n- [ ] E (after: D)\n"
    assert [step.split()[0] for step in _plan(tmp_path, text)] == ["A", "B", "C", "D", "E"]


def test_goal_and_epoch_are_recorded_and_status_json_tells_alive_from_dead(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert bounded.run("owned", 30, _py("print(1)"), tmp_path, rerun=False, goal="g1", epoch=3) == 0
    assert (_record(tmp_path, "owned")["goal"], _record(tmp_path, "owned")["epoch"]) == ("g1", 3)
    assert bounded.run("plain", 30, _py("print(1)"), tmp_path, rerun=False) == 0
    assert "goal" not in _record(tmp_path, "plain")
    dead = {"name": "lost", "state": "running", "pid": 0, "child_pid": 0, "limit_s": 60, "exit_code": None}
    (tmp_path / "lost.task.json").write_text(json.dumps(dead), encoding="utf-8")
    capsys.readouterr()
    assert bounded.status(tmp_path, as_json=True) == 0
    shown = {r["name"]: r for r in json.loads(capsys.readouterr().out)}
    assert shown["lost"]["alive"] is False and shown["lost"]["state"] == "cancelled"
    assert shown["owned"]["alive"] is False and shown["owned"]["pid"]


def test_status_json_reports_a_live_producer_as_alive(tmp_path: Path) -> None:
    holder = subprocess.Popen(  # noqa: S603
        [
            sys.executable,
            str(SCRIPT),
            "run",
            "--name",
            "live",
            "--limit",
            "60",
            "--dir",
            str(tmp_path),
            "--goal",
            "g2",
            "--epoch",
            "7",
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
        ],
    )
    try:
        assert _wait_for(lambda: (tmp_path / "live.task.json").is_file() and _record(tmp_path, "live")["child_pid"])
        out = subprocess.run(  # noqa: S603
            [sys.executable, str(SCRIPT), "status", "--dir", str(tmp_path), "--json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        live = json.loads(out)[0]
        assert live["alive"] is True and live["pid"] > 0 and (live["goal"], live["epoch"]) == ("g2", 7)
        again = subprocess.run(  # noqa: S603
            [sys.executable, str(SCRIPT), "run", "--name", "live", "--limit", "5", "--dir", str(tmp_path), "--", "x"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert again.returncode == bounded.EXIT_RUNNING
    finally:
        subprocess.run([sys.executable, str(SCRIPT), "cancel", "--name", "live", "--dir", str(tmp_path)], check=False)  # noqa: S603
        holder.wait(timeout=30)
