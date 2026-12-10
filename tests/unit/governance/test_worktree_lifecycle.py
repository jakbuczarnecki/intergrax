# © Artur Czarnecki. All rights reserved.
"""Worktree lifecycle: safe reclaim after integration, absolute protection of everything else (temporary repos only)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[3] / "scripts" / "hooks"
sys.path.insert(0, str(HOOKS))
import igx_git_scope  # noqa: E402
import igx_reconcile as hook  # noqa: E402 - the sweep moved into reconcile (package C)
import igx_worktree_lifecycle as lc  # noqa: E402

DAYS3 = 3 * 86400
ME, OTHER = "sess-me", "sess-other"


def git(cwd: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=cwd, check=True, capture_output=True, text=True,
    )  # fmt: skip
    return done.stdout.strip()


class World:
    """``<base>/repo`` (main, ``development``), ``<base>/origin.git`` and worktrees under ``<base>/_wt/repo``."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.main = base / "repo"
        self.main.mkdir()
        git(self.main, "init", "-q", "-b", "development")
        (self.main / ".gitignore").write_text(".venv/\n.tmp/\n", encoding="utf-8")
        (self.main / "a.txt").write_text("a", encoding="utf-8")
        git(self.main, "add", ".")
        git(self.main, "commit", "-q", "-m", "base")
        git(base, "init", "-q", "--bare", "origin.git")
        git(self.main, "remote", "add", "origin", str(base / "origin.git"))
        git(self.main, "push", "-q", "origin", "development")
        git(self.main, "fetch", "-q", "origin")
        self.wt = base / "_wt" / "repo"
        self.wt.mkdir(parents=True)

    def repo(self, *, now: float | None = None, registry: list[dict] | None = None, prs: list[dict] | None = None):
        repo = lc.Repo(self.main, now=now, registry=registry if registry is not None else [])
        repo._prs = prs if prs is not None else []
        return repo

    def add(self, slug: str, *, owner: str | None = ME, agent: str = "", commit: str = "", ignored_mb: int = 0) -> Path:
        path = self.wt / slug
        git(self.main, "worktree", "add", "-q", "-b", f"igx/{slug}", str(path), "origin/development")
        if commit:
            (path / f"{commit}.txt").write_text(commit, encoding="utf-8")
            git(path, "add", ".")
            git(path, "commit", "-q", "-m", commit)
        if ignored_mb:
            (path / ".venv").mkdir()
            (path / ".venv" / "blob.bin").write_bytes(b"x" * ignored_mb * 1024 * 1024)
        if owner:
            self.claim("worktree", lc.key(path), owner, agent)
            self.claim("branch", f"igx/{slug}", owner, agent)
        return path

    def claim(self, kind: str, name: str, session: str, agent: str = "") -> None:
        digest = hashlib.sha256(f"{kind}:{name}".encode()).hexdigest()[:32]
        folder = self.main / ".git" / "igx-owners"
        folder.mkdir(exist_ok=True)
        data = {"kind": kind, "name": name, "session": session, "agent": agent}
        (folder / f"{digest}.json").write_text(json.dumps(data), encoding="utf-8")

    def integrate(self, slug: str) -> None:
        """Fast-forward development to the branch and publish it (the package is integrated)."""
        git(self.main, "fetch", "-q", "origin")
        sha = git(self.wt / slug, "rev-parse", "HEAD")
        git(self.main, "push", "-q", "origin", f"{sha}:refs/heads/development")
        git(self.main, "fetch", "-q", "origin")

    def registered(self) -> set[str]:
        return {lc.key(e.path) for e in lc.Repo(self.main).worktrees()}


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def far() -> float:
    return time.time() + DAYS3


def test_integrated_clean_worktree_is_removed_and_space_is_released(world: World) -> None:
    path = world.add("pkg-a", commit="work", ignored_mb=8)
    world.integrate("pkg-a")
    before = lc.free_bytes(world.main)
    result = lc.reclaim(world.repo(), scope="session", session=ME)
    assert [Path(r["path"]).name for r in result["removed"]] == ["pkg-a"]
    assert not path.exists() and lc.key(path) not in world.registered()
    assert result["freed_bytes"] >= 8 * 1024 * 1024
    assert lc.free_bytes(world.main) >= before - 1024 * 1024
    assert git(world.main, "branch", "--list", "igx/pkg-a") == ""
    assert not list((world.main / ".git" / "igx-owners").glob("*.json"))
    assert '"removed"' in (world.main / ".git" / "igx-worktree-ledger.jsonl").read_text(encoding="utf-8")


def test_second_run_is_a_noop(world: World) -> None:
    world.add("pkg-a", commit="work")
    world.integrate("pkg-a")
    lc.reclaim(world.repo(), scope="session", session=ME)
    again = lc.reclaim(world.repo(), scope="all", session=ME)
    assert again["removed"] == [] and again["kept"] == []


def test_squash_merged_branch_is_removed_only_with_the_merged_pr(world: World) -> None:
    path = world.add("pkg-s", commit="work")
    tip = git(path, "rev-parse", "HEAD")
    pr = {"number": 7, "state": "MERGED", "headRefName": "igx/pkg-s", "headRefOid": tip, "baseRefName": "development"}
    kept = lc.reclaim(world.repo(prs=[]), scope="session", session=ME)
    assert path.exists() and "not-integrated" in kept["kept"][0]["reasons"][0]
    done = lc.reclaim(world.repo(prs=[pr]), scope="session", session=ME)
    assert not path.exists() and len(done["removed"]) == 1


def test_open_or_closed_pr_is_not_integration(world: World) -> None:
    path = world.add("pkg-o", commit="work")
    tip = git(path, "rev-parse", "HEAD")
    for state in ("OPEN", "CLOSED"):
        pr = {"number": 8, "state": state, "headRefName": "igx/pkg-o", "headRefOid": tip, "baseRefName": "development"}
        lc.reclaim(world.repo(prs=[pr]), scope="session", session=ME)
        assert path.exists()


def test_local_commit_after_the_merged_pr_head_is_kept(world: World) -> None:
    path = world.add("pkg-l", commit="work")
    old = git(path, "rev-parse", "HEAD")
    (path / "late.txt").write_text("late", encoding="utf-8")
    git(path, "add", ".")
    git(path, "commit", "-q", "-m", "late")
    pr = {"number": 9, "state": "MERGED", "headRefName": "igx/pkg-l", "headRefOid": old, "baseRefName": "development"}
    lc.reclaim(world.repo(prs=[pr]), scope="session", session=ME)
    assert path.exists()


def test_dependent_open_pr_keeps_the_stack_base(world: World) -> None:
    path = world.add("pkg-b", commit="work")
    tip = git(path, "rev-parse", "HEAD")
    prs = [
        {"number": 1, "state": "MERGED", "headRefName": "igx/pkg-b", "headRefOid": tip, "baseRefName": "development"},
        {"number": 2, "state": "OPEN", "headRefName": "igx/next", "headRefOid": "f" * 40, "baseRefName": "igx/pkg-b"},
    ]
    result = lc.reclaim(world.repo(prs=prs), scope="session", session=ME)
    assert path.exists() and "dependent-pr" in result["kept"][0]["reasons"][0]


def test_uncommitted_changes_keep_the_worktree_but_ignored_files_do_not(world: World) -> None:
    dirty = world.add("pkg-d")
    (dirty / "new.txt").write_text("unsaved", encoding="utf-8")
    clean = world.add("pkg-c", ignored_mb=1)
    result = lc.reclaim(world.repo(), scope="session", session=ME)
    assert dirty.exists() and not clean.exists()
    assert "uncommitted-changes" in result["kept"][0]["reasons"][0]
    assert (dirty / "new.txt").read_text(encoding="utf-8") == "unsaved"


def test_unpublished_commits_are_kept(world: World) -> None:
    path = world.add("pkg-u", commit="local-only")
    result = lc.reclaim(world.repo(), scope="session", session=ME)
    assert path.exists()
    reasons = " ".join(result["kept"][0]["reasons"])
    assert "not-integrated" in reasons and "unpublished-commits" in reasons


def test_in_progress_operation_and_lock_keep_the_worktree(world: World) -> None:
    busy = world.add("pkg-m")
    locked = world.add("pkg-k")
    (Path(git(busy, "rev-parse", "--absolute-git-dir")) / "MERGE_HEAD").write_text("x", encoding="utf-8")
    git(world.main, "worktree", "lock", str(locked))
    result = lc.reclaim(world.repo(), scope="session", session=ME)
    assert busy.exists() and locked.exists()
    text = json.dumps(result["kept"])
    assert "operation-in-progress" in text and "locked" in text


def test_main_checkout_and_protected_branches_are_never_removed(world: World) -> None:
    result = lc.reclaim(world.repo(now=far()), scope="all", session=ME, include_unowned=True)
    assert world.main.exists() and all(Path(r["path"]) != world.main for r in result["removed"])
    entries = lc.inventory(world.repo(), with_size=False)
    assert entries[0].is_main and "main-checkout" in entries[0].blockers


def test_active_session_of_another_owner_is_protected(world: World) -> None:
    path = world.add("pkg-x", owner=OTHER)
    world.integrate("pkg-x")
    now = far()
    active = {"sessionId": "local_live", "cliSessionId": OTHER, "cwd": str(path), "isArchived": False,
              "lastActivityAt": (now - 60) * 1000}  # fmt: skip
    result = lc.reclaim(world.repo(now=now, registry=[active]), scope="all", session=ME)
    assert path.exists() and "active" in result["kept"][0]["reasons"][0]
    idle = {**active, "lastActivityAt": (now - 40 * 3600) * 1000}
    lc.reclaim(world.repo(now=now, registry=[idle]), scope="all", session=ME)
    assert not path.exists()


def test_recent_file_activity_protects_a_foreign_worktree_but_not_my_own(world: World) -> None:
    other = world.add("pkg-f", owner=OTHER)
    mine = world.add("pkg-g", owner=ME)
    result = lc.reclaim(world.repo(), scope="all", session=ME)
    assert other.exists() and not mine.exists()
    assert "files changed" in result["kept"][0]["reasons"][0]


def test_session_scope_touches_only_that_session(world: World) -> None:
    other = world.add("pkg-p", owner=OTHER)
    mine = world.add("pkg-q", owner=ME)
    lc.reclaim(world.repo(now=far()), scope="session", session=ME)
    assert other.exists() and not mine.exists()
    lc.reclaim(world.repo(now=far()), scope="all", session=ME)
    assert not other.exists()


def test_subagent_scope_releases_only_that_agents_worktree(world: World) -> None:
    sub = world.add("pkg-s1", agent="agent1")
    sibling = world.add("pkg-s2", agent="agent2")
    lc.reclaim(world.repo(), scope="session", session=ME, agent="agent1")
    assert not sub.exists() and sibling.exists()


def test_undetermined_ownership_is_never_removed_without_the_operator_flag(world: World) -> None:
    unowned = world.add("pkg-n", owner=None)
    foreign = world.base / "elsewhere"
    git(world.main, "worktree", "add", "-q", "-b", "igx/foreign", str(foreign), "origin/development")
    lc.reclaim(world.repo(now=far()), scope="all", session=ME)
    assert unowned.exists() and foreign.exists()
    entries = {Path(e.path).name: e for e in lc.inventory(world.repo(now=far()), with_size=False)}
    assert entries["pkg-n"].kind == "layout" and "ownership-undetermined" in entries["pkg-n"].blockers[0]
    lc.reclaim(world.repo(now=far()), scope="all", session=ME, include_unowned=True)
    assert not unowned.exists() and foreign.exists()  # never outside <parent>/_wt/<repo>


def test_unowned_worktree_must_also_be_idle_for_two_days(world: World) -> None:
    unowned = world.add("pkg-r", owner=None)
    lc.reclaim(world.repo(), scope="all", session=ME, include_unowned=True)
    assert unowned.exists()


def test_registry_session_determines_ownership_of_a_historical_worktree(world: World) -> None:
    path = world.add("pkg-h", owner=None)
    old = {"sessionId": "local_old", "cliSessionId": "s-old", "cwd": str(path), "isArchived": True,
           "lastActivityAt": (far() - 90 * 3600) * 1000}  # fmt: skip
    entry = next(
        e for e in lc.inventory(world.repo(now=far(), registry=[old]), with_size=False) if e.path.endswith("pkg-h")
    )
    assert entry.kind == "registry" and entry.removable


def test_evidence_is_archived_before_removal(world: World) -> None:
    path = world.add("pkg-e")
    (path / ".tmp" / "proof" / "run1").mkdir(parents=True)
    (path / ".tmp" / "proof" / "run1" / "out.json").write_text('{"ok": true}', encoding="utf-8")
    lc.reclaim(world.repo(), scope="session", session=ME)
    assert not path.exists()
    saved = list((world.wt / "_evidence").glob("pkg-e-*/.tmp_proof/run1/out.json"))
    assert saved and saved[0].read_text(encoding="utf-8") == '{"ok": true}'


def test_dry_run_changes_nothing_and_reports_space(world: World) -> None:
    path = world.add("pkg-z", ignored_mb=4)
    result = lc.reclaim(world.repo(), scope="session", session=ME, dry_run=True)
    assert path.exists() and result["freed_bytes"] >= 4 * 1024 * 1024
    assert not (world.main / ".git" / "igx-worktree-ledger.jsonl").exists()


def test_held_lock_skips_and_stale_lock_is_taken_over(world: World) -> None:
    path = world.add("pkg-w")
    lock = world.main / ".git" / "igx-owners" / "reclaim.lock"
    lock.write_text("1 1", encoding="utf-8")
    assert "lock" in lc.reclaim(world.repo(), scope="session", session=ME)["skipped"] and path.exists()
    old = time.time() - 3600
    os.utime(lock, (old, old))
    assert lc.reclaim(world.repo(), scope="session", session=ME)["skipped"] == "" and not path.exists()


def test_interrupted_removal_is_finished_by_the_next_run(world: World) -> None:
    path = world.add("pkg-i", ignored_mb=1)
    git(world.main, "worktree", "remove", str(path))
    path.mkdir()
    (path / "left.bin").write_bytes(b"x" * 1024)
    lc.ledger(lc.Repo(world.main), event="intent", path=str(path))
    result = lc.reclaim(world.repo(), scope="all", session=ME)
    assert not path.exists() and result["leftovers"]


def test_disk_admission_limits_new_worktrees(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    assert lc.admission(world.repo())[0]
    monkeypatch.setenv("IGX_WT_MIN_FREE_GB", "99999999")
    ok, message = lc.admission(world.repo())
    assert not ok and "igx_gov worktrees reclaim" in message
    caller = igx_git_scope.Caller({"session_id": ME}, "")
    repo = igx_git_scope.Repo(str(world.main))
    verdict = igx_git_scope._worktree(repo, ["add", "-b", "x", str(world.wt / "new")], str(world.main), caller)
    assert verdict[0] == "deny" and "limited" in verdict[1]
    monkeypatch.setenv("IGX_WT_MIN_FREE_GB", "0")
    assert igx_git_scope._worktree(repo, ["add", "-b", "x", str(world.wt / "new")], str(world.main), caller)[0] == ""


def test_hook_command_targets_the_finished_session_or_subagent() -> None:
    assert hook.sweep_command({}) is None
    argv = hook.sweep_command({"session_id": "s1", "agent_id": "a1", "hook_event_name": "SubagentStop"})
    assert argv and argv[-2:] == ["--agent", "a1"] and "s1" in argv
    ended = hook.sweep_command({"session_id": "s1", "hook_event_name": "SessionEnd"})
    assert ended and "--agent" not in ended


def test_hook_never_fails_or_prompts(world: World) -> None:
    done = subprocess.run(
        [sys.executable, str(HOOKS / "igx_reconcile.py"), "subagent-stop"],
        input="not json", capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0 and done.stdout == ""


def test_cli_inventory_is_a_dry_run_with_owner_and_space(world: World) -> None:
    path = world.add("pkg-cli", ignored_mb=2)
    env = {**os.environ, "APPDATA": str(world.base / "no"), "LOCALAPPDATA": str(world.base / "no")}
    done = subprocess.run(
        [sys.executable, str(HOOKS / "igx_worktree_lifecycle.py"), "inventory", "--json"],
        cwd=world.main, capture_output=True, text=True, check=False, env=env,
    )  # fmt: skip
    data = json.loads(done.stdout)
    row = next(r for r in data["worktrees"] if r["path"].endswith("pkg-cli"))
    assert path.exists() and row["owner"].startswith("session") and row["size_bytes"] >= 2 * 1024 * 1024
    assert {"pr", "dirty", "removable", "blockers", "unpublished_commits"} <= set(row)
    assert data["reclaimable_bytes"] >= 0
