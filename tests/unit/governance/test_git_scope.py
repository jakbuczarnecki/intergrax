# © Artur Czarnecki. All rights reserved.
"""Own worktrees and branches are managed without prompts; other resources stay protected (F41)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[3] / "scripts" / "hooks" / "igx_bash_guard.py"
ME, OTHER = "session-me", "session-other"


def _git(cwd: Path, *args: str) -> None:
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args]
    subprocess.run(command, cwd=cwd, check=True, capture_output=True)


class World:
    def __init__(self, base: Path) -> None:
        self.base = base
        self.main = base / "main"
        self.main.mkdir()
        _git(self.main, "init", "-q", "-b", "development")
        (self.main / "a.txt").write_text("a", encoding="utf-8")
        _git(self.main, "add", "a.txt")
        _git(self.main, "commit", "-q", "-m", "base")
        self.transcript = base / "projects" / f"{ME}.jsonl"

    def run(self, command: str, *, cwd: Path | None = None, session: str = ME, agent: str = "", project=None) -> str:
        payload = {
            "tool_name": "Bash",
            "tool_input": {"command": command},
            "cwd": str(cwd or self.main),
            "session_id": session,
            "transcript_path": str(self.transcript),
        }
        if agent:
            payload["agent_id"] = agent
        env = {**os.environ, "CLAUDE_PROJECT_DIR": str(project or self.main)}
        done = subprocess.run(
            [sys.executable, str(HOOK)], input=json.dumps(payload), capture_output=True, text=True, env=env, check=False
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)["hookSpecificOutput"]["permissionDecision"] if done.stdout else ""

    def add(self, name: str, *, session: str = ME, agent: str = "") -> Path:
        """Create a worktree the way a caller does: the hook sees the command, then git runs it."""
        path = self.base / "wt" / name
        assert self.run(f'git worktree add -b {name} "{path.as_posix()}"', session=session, agent=agent) == ""
        _git(self.main, "worktree", "add", "-q", "-b", name, str(path))
        return path

    def native(self, agent: str) -> Path:
        path = self.main / ".claude" / "worktrees" / f"agent-{agent}"
        _git(self.main, "worktree", "add", "-q", "-b", f"worktree-agent-{agent}", str(path))
        return path


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def _cleanup_commands(path: Path, branch: str) -> list[str]:
    target = path.as_posix()
    return [
        f'git -C "{target}" restore a.txt',
        f'git -C "{target}" checkout -- a.txt',
        f'git worktree remove "{target}"',
        f'git worktree remove --force "{target}"',
        f"git branch -D {branch}",
    ]


def test_own_resources_need_no_prompt(world: World) -> None:
    path = world.add("mine")
    for command in _cleanup_commands(path, "mine"):
        assert world.run(command) == "", command
    assert world.run("git switch --detach HEAD", cwd=path) == ""
    assert world.run("git checkout --detach HEAD", cwd=path) == ""


def test_foreign_resources_are_denied(world: World) -> None:
    path = world.add("theirs", session=OTHER)
    for command in _cleanup_commands(path, "theirs"):
        assert world.run(command) == "deny", command
    assert world.run("git restore .", cwd=path) == "deny"
    assert world.run("git switch -f development", cwd=path) == "deny"


def test_subagent_cannot_clean_a_sibling_but_the_orchestrator_can(world: World) -> None:
    path = world.add("lane", agent="aa11")
    remove = f'git worktree remove "{path.as_posix()}"'
    assert world.run(remove, agent="bb22") == "deny"
    assert world.run(remove, agent="aa11") == ""
    assert world.run(remove) == ""


def test_native_worktrees_follow_the_agent_id_and_session_transcripts(world: World) -> None:
    path = world.native("cc33")
    remove = f'git worktree remove "{path.as_posix()}"'
    assert world.run("git restore a.txt", cwd=path, agent="cc33") == ""
    assert world.run("git restore a.txt", cwd=path, agent="dd44") == "deny"
    assert world.run(remove) == "deny"  # not one of this session's subagents
    record = world.transcript.with_suffix("") / "subagents" / "agent-cc33.jsonl"
    record.parent.mkdir(parents=True)
    record.write_text("", encoding="utf-8")
    assert world.run(remove) == ""
    _git(world.main, "worktree", "lock", str(path))
    assert world.run(remove) == "deny"  # still in use


def test_session_started_in_a_worktree_owns_it(world: World) -> None:
    path = world.add("desk", session=OTHER)
    assert world.run("git restore a.txt", cwd=path, project=path) == ""


def test_unpushed_commits_are_not_lost(world: World) -> None:
    path = world.add("wip")
    _git(path, "commit", "-q", "--allow-empty", "-m", "only here")
    assert world.run("git branch -D wip") == "deny"
    _git(path, "switch", "-q", "--detach")
    _git(path, "commit", "-q", "--allow-empty", "-m", "on no branch")
    assert world.run(f'git worktree remove --force "{path.as_posix()}"') == "deny"


def test_main_checkout_still_asks(world: World) -> None:
    for command in (
        "git switch --detach HEAD",
        "git switch -c topic",
        "git checkout --detach HEAD",
        "git checkout -- a.txt",
        "git restore a.txt",
        "git switch -f development",
    ):
        assert world.run(command) == "ask", command
    assert world.run("git switch development") == ""
    assert world.run("git status") == ""


def test_protected_branches_and_unverifiable_targets_are_denied(world: World) -> None:
    for command in (
        "git branch -D development",
        "git branch -f main HEAD",
        'git worktree remove "$WT"',
        'git -C "$WT" restore a.txt',
        f'git worktree remove "{world.main.as_posix()}"',
    ):
        assert world.run(command) == "deny", command
    assert world.run("git branch -d merged-topic") == ""  # git refuses unmerged branches itself


def test_commit_message_text_is_not_an_operation(world: World) -> None:
    assert world.run('git commit -m "docs: git restore . and git branch -D x"') == ""
    assert world.run("git commit -F - <<EOF\ngit restore .\nEOF") == ""
