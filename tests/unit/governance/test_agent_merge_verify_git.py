"""verify_merge_commit against real git objects: a head behind base verifies via the clean merge tree (T-IGX-176-A)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
from scripts.governance import agent_merge as am

PR = 42


def _git(repo: Path, *args: str, stdin: str | None = None) -> str:
    done = subprocess.run(  # noqa: S603
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        input=stdin,
        check=True,  # noqa: S607
    )
    return done.stdout.strip()


def _commit(repo: Path, name: str, text: str, msg: str) -> str:
    (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


class GitRunner:
    """Delegates git to the tmp repo; ``git fetch`` is a no-op; ``gh pr view`` answers the merge commit."""

    def __init__(self, repo: Path, merged: str) -> None:
        self.repo, self.merged = repo, merged

    def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
        cmd = list(cmd)
        if cmd[:3] == ["gh", "pr", "view"] and "mergeCommit" in cmd:
            return 0, json.dumps({"mergeCommit": {"oid": self.merged}}), ""
        if cmd[:2] == ["git", "fetch"]:
            return 0, "", ""
        if cmd[0] == "git":
            done = subprocess.run(cmd, cwd=self.repo, capture_output=True, text=True, check=False)  # noqa: S603
            return done.returncode, done.stdout, done.stderr
        raise AssertionError(f"unexpected command {cmd}")


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    root = tmp_path_factory.mktemp("verify_git")
    _git(root, "init", "-q", "-b", "development")
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "commit.gpgsign", "false")
    base_a = _commit(root, "x", "x0\n", "A")
    _git(root, "checkout", "-q", "-b", "feature")
    head = _commit(root, "x", "x1\n", "head changes x")
    _git(root, "checkout", "-q", "development")
    base_b = _commit(root, "y", "y1\n", "development changes y")
    _git(root, "merge", "-q", "--no-ff", "-m", "merge feature", "feature")
    merged = _git(root, "rev-parse", "HEAD")
    tree = _git(root, "rev-parse", "HEAD^{tree}")
    return {"root": root, "A": base_a, "B": base_b, "head": head, "M": merged, "tree": tree}


def test_merge_of_behind_head_verifies(repo: dict[str, object]) -> None:
    root, merged, head = repo["root"], str(repo["M"]), str(repo["head"])
    assert _git(root, "rev-parse", f"{merged}^{{tree}}") != _git(root, "rev-parse", f"{head}^{{tree}}")
    assert am.verify_merge_commit(GitRunner(root, merged), PR, "merge", str(repo["B"]), head) == []


def test_squash_on_base_with_merge_tree_verifies(repo: dict[str, object]) -> None:
    root, base = repo["root"], str(repo["B"])
    squash = _git(root, "commit-tree", str(repo["tree"]), "-p", base, "-m", "squash")
    assert am.verify_merge_commit(GitRunner(root, squash), PR, "squash", base, str(repo["head"])) == []


def test_tampered_tree_is_refused(repo: dict[str, object]) -> None:
    root, base, head = repo["root"], str(repo["B"]), str(repo["head"])
    blob = _git(root, "hash-object", "-w", "--stdin", stdin="unauthorized\n")
    listing = _git(root, "ls-tree", str(repo["tree"])) + f"\n100644 blob {blob}\tz\n"
    tampered_tree = _git(root, "mktree", stdin=listing)
    tampered = _git(root, "commit-tree", tampered_tree, "-p", base, "-p", head, "-m", "tampered")
    errors = am.verify_merge_commit(GitRunner(root, tampered), PR, "merge", base, head)
    assert len(errors) == 1 and "tree" in errors[0]


def test_wrong_parents_are_refused(repo: dict[str, object]) -> None:
    root, head = repo["root"], str(repo["head"])
    errors = am.verify_merge_commit(GitRunner(root, str(repo["M"])), PR, "merge", str(repo["A"]), head)
    assert any("parents" in e for e in errors)


@pytest.fixture
def development(repo: dict[str, object]):
    """Point origin/development of the shared repo at a commit for one test only."""
    root = repo["root"]
    yield lambda sha: _git(root, "update-ref", am.BASE_REF, sha)
    _git(root, "update-ref", "-d", am.BASE_REF)


@pytest.mark.parametrize("method", ["squash", "merge"])
def test_newer_development_parent_verifies(repo: dict[str, object], development, method: str) -> None:
    root, head = repo["root"], str(repo["head"])
    parents = ["-p", str(repo["B"])] + (["-p", head] if method == "merge" else [])
    merged = _git(root, "commit-tree", str(repo["tree"]), *parents, "-m", "landed after a parallel merge")
    development(merged)
    # The guard evaluated base A; development had moved to B before the merge landed.
    assert am.verify_merge_commit(GitRunner(root, merged), PR, method, str(repo["A"]), head) == []


@pytest.mark.parametrize("case", ["wrong_tree", "parent_not_on_development", "parent_not_from_base", "second_parent"])
def test_other_parent_is_refused(repo: dict[str, object], development, case: str) -> None:
    root, head, base_a, base_b = repo["root"], str(repo["head"]), str(repo["A"]), str(repo["B"])
    tree, parents, base, method = str(repo["tree"]), ["-p", base_b], base_a, "squash"
    if case == "wrong_tree":
        tree = _git(root, "rev-parse", f"{head}^{{tree}}")
    if case == "parent_not_from_base":
        base = head
    if case == "second_parent":
        parents, method = ["-p", base_b, "-p", base_a], "merge"
    merged = _git(root, "commit-tree", tree, *parents, "-m", case)
    development(base_a if case == "parent_not_on_development" else merged)
    assert am.verify_merge_commit(GitRunner(root, merged), PR, method, base, head)


def test_conflicting_base_and_head_fail_closed(repo: dict[str, object]) -> None:
    root, head = repo["root"], str(repo["head"])
    blob = _git(root, "hash-object", "-w", "--stdin", stdin="x-conflict\n")
    conflict_tree = _git(root, "mktree", stdin=f"100644 blob {blob}\tx\n")
    base = _git(root, "commit-tree", conflict_tree, "-p", str(repo["A"]), "-m", "base changes x differently")
    merged = _git(root, "commit-tree", str(repo["tree"]), "-p", base, "-p", head, "-m", "merge")
    errors = am.verify_merge_commit(GitRunner(root, merged), PR, "merge", base, head)
    assert len(errors) == 1 and "expected tree unknown" in errors[0]
