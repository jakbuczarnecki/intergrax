# © Artur Czarnecki. All rights reserved.
"""Rules allow worktree and branch management; the hook scopes it by ownership (F39, F41)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PERMISSIONS = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]


def _matches(rule: str, call: str) -> bool:
    if rule.endswith(" *)") and rule.count("*") == 1:
        if call == rule[:-3] + ")":
            return True
    return re.fullmatch(".*".join(map(re.escape, rule.split("*"))), call) is not None


def _decision(tool: str, command: str) -> str:
    call = f"{tool}({command})"
    for kind in ("deny", "ask", "allow"):
        if any(_matches(rule, call) for rule in PERMISSIONS[kind]):
            return kind
    return "prompt"


@pytest.mark.parametrize("tool", ["Bash", "PowerShell"])
@pytest.mark.parametrize(
    "command",
    [
        "git worktree remove D:/_wt/repo/x",
        "git -C D:/repo worktree remove D:/_wt/repo/x",
        "git worktree prune",
        "git -C D:/repo worktree prune",
    ],
)
def test_plain_cleanup_is_allowed(tool: str, command: str) -> None:
    assert _decision(tool, command) == "allow"


@pytest.mark.parametrize("tool", ["Bash", "PowerShell"])
@pytest.mark.parametrize(
    "command",
    [
        'git commit -q -m "fix: x"',
        'git commit -q -m "fix: x" -m "Second paragraph."',
        'git commit -q -m "fix: x" -m "Touched files are brought to a clean ruff state."',
        'git commit -q -m "docs: never push to main or push to development by hand"',
        'git commit -m "docs: explain why git reset --hard and branch -D ask"',
        'git -C D:/_wt/repo/x commit -q -m "fix: x" -m "Brought to a clean ruff state."',
    ],
)
def test_commit_message_words_do_not_change_the_decision(tool: str, command: str) -> None:
    """F39: a commit message must not match a rule written for another git subcommand."""
    assert _decision(tool, command) == "allow"


@pytest.mark.parametrize("tool", ["Bash", "PowerShell"])
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("git clean -xdf", "ask"),
        ("git clean -d -f", "ask"),
        ("git clean -n", "allow"),
        ("git clean -nd", "allow"),
        ("git -C D:/repo clean --dry-run", "allow"),
        ("git clean -fdx", "ask"),
        ("git -C D:/repo clean -fdx", "ask"),
        ("git -C D:/repo clean src -f", "ask"),
        ("git -C D:/repo reset --hard HEAD~1", "ask"),
        ("git -C D:/repo push origin development", "deny"),
        ("git -C D:/repo push origin HEAD:main", "deny"),
        ("git -C D:/repo push --force origin x", "deny"),
        ("git -C D:/repo commit --no-verify -m x", "deny"),
    ],
)
def test_destructive_forms_stay_guarded(tool: str, command: str, expected: str) -> None:
    assert _decision(tool, command) == expected


@pytest.mark.parametrize("tool", ["Bash", "PowerShell"])
@pytest.mark.parametrize(
    "command",
    [
        "git worktree remove --force D:/_wt/repo/x",
        "git restore a.py",
        "git checkout -- a.py",
        "git checkout --detach abc",
        "git switch --detach abc",
        "git switch --detach origin/development",
        "git switch -d 1a2b3c4",
        "git switch feature/x",
        "git checkout --detach origin/development",
        "git checkout origin/development",
        "git checkout 1a2b3c4",
        "git -C D:/repo switch --detach origin/development",
        "git -C D:/repo checkout origin/development",
        "git switch -f abc",
        "git branch -d x",
        "git branch -D x",
        "git -C D:/repo restore a.py",
        "git -C D:/repo checkout --detach",
        "git -C D:/repo worktree remove -f D:/_wt/repo/x",
    ],
)
def test_ownership_scoped_forms_are_allowed_by_rules(tool: str, command: str) -> None:
    """``scripts/hooks/igx_git_scope.py`` narrows these; see ``test_git_scope.py``."""
    assert _decision(tool, command) == "allow"
