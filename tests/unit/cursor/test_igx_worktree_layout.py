"""Worktree path layout and Cursor shell guard integration."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
LAYOUT = ROOT / "scripts/cursor/igx_worktree_layout.py"
GUARD = ROOT / "scripts/hooks/igx_cursor_integration_guard.py"


def _load_layout():
    spec = importlib.util.spec_from_file_location("igx_worktree_layout_t", LAYOUT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_guard():
    spec = importlib.util.spec_from_file_location("igx_cursor_integration_guard_wt", GUARD)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


layout = _load_layout()
guard = _load_guard()


MAIN = layout.git_toplevel(ROOT) or ROOT
MAIN_POSIX = MAIN.as_posix()
WT_POSIX = layout.worktree_destination(MAIN, "af-0003-qual").as_posix()


def test_validate_denies_inside_repo(tmp_path: Path) -> None:
    main = tmp_path / "Projekty" / "intergrax"
    bad = main / ".tmp/session/foo/wt"
    reason = layout.validate_worktree_destination(bad, main)
    assert reason is not None
    assert "_wt" in reason


def test_validate_accepts_canonical_path(tmp_path: Path) -> None:
    main = tmp_path / "Projekty" / "intergrax"
    ok = tmp_path / "Projekty" / "_wt" / "intergrax" / "af-0003-qual"
    assert layout.validate_worktree_destination(ok, main) is None


@pytest.mark.parametrize(
    "template",
    [
        "git worktree add --detach {main}/.tmp/session/x/wt 44c118f",
        'git -C "{main}" worktree add {main}/_agent/foo development',
    ],
)
def test_guard_denies_bad_worktree_destinations(template: str) -> None:
    cmd = template.format(main=MAIN_POSIX)
    assert guard.decide({"command": cmd, "cwd": str(MAIN)})["permission"] == "deny"


def test_guard_allows_canonical_worktree_add() -> None:
    cmd = f"git worktree add --detach {WT_POSIX} 44c118f"
    assert guard.decide({"command": cmd, "cwd": str(MAIN)})["permission"] == "allow"
