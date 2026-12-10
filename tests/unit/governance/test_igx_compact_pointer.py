# © Artur Czarnecki. All rights reserved.
"""Tests for the SessionStart(compact) checkpoint-pointer hook (T-PLAT-280-D)."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pytest
from scripts.hooks import igx_compact_pointer as hook


def _repo(tmp_path: Path, branch: str = "feat/x-1") -> Path:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text(f"ref: refs/heads/{branch}\n", encoding="utf-8")
    return tmp_path


def _checkpoint(root: Path, name: str, text: str = "SECRET CHECKPOINT BODY") -> Path:
    directory = root / ".tmp" / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def test_points_at_the_checkpoint_of_the_current_branch_without_its_content(
    tmp_path: Path,
) -> None:
    root = _repo(tmp_path)
    _checkpoint(root, "feat_x-1.md")
    out = hook.handle({"source": "compact", "cwd": str(root)})
    assert out is not None
    context = out["hookSpecificOutput"]["additionalContext"]  # type: ignore[index]
    assert ".tmp/checkpoints/feat_x-1.md" in context
    assert "SECRET CHECKPOINT BODY" not in json.dumps(out)


def test_no_checkpoint_or_no_branch_means_no_output(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    assert hook.handle({"source": "compact", "cwd": str(root)}) is None
    (root / ".git" / "HEAD").write_text("0123abcd\n", encoding="utf-8")  # detached HEAD
    _checkpoint(root, "feat_x-1.md")
    assert hook.handle({"source": "compact", "cwd": str(root)}) is None
    assert hook.handle({"source": "compact", "cwd": str(tmp_path / "nowhere")}) is None


def test_only_compact_and_resume_sources_trigger_the_pointer(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _checkpoint(root, "feat_x-1.md")
    assert hook.handle({"source": "startup", "cwd": str(root)}) is None
    assert hook.handle({"source": "clear", "cwd": str(root)}) is None
    assert hook.handle({"source": "resume", "cwd": str(root)}) is not None
    assert hook.handle({"cwd": str(root)}) is not None  # source missing: treated as compact


@pytest.mark.parametrize(
    "branch",
    ["../../etc/passwd", "a/../../b", "..", "...", "/abs/path", "feat\\win\\path", "", "a b?c*d"],
)
def test_hostile_branch_names_cannot_escape_the_checkpoint_directory(tmp_path: Path, branch: str) -> None:
    name = hook.safe_name(branch)
    assert "/" not in name and "\\" not in name and not name.startswith(".")
    assert name.endswith(".md") and name != ".md"
    root = _repo(tmp_path, branch or "x")
    outside = tmp_path / "outside.md"
    outside.write_text("x", encoding="utf-8")
    out = hook.handle({"source": "compact", "cwd": str(root)})
    assert out is None or "outside.md" not in json.dumps(out)


def test_linked_worktree_gitdir_file_is_followed(tmp_path: Path) -> None:
    gitdir = tmp_path / "main" / ".git" / "worktrees" / "wt1"
    gitdir.mkdir(parents=True)
    (gitdir / "HEAD").write_text("ref: refs/heads/feat/wt-branch\n", encoding="utf-8")
    worktree = tmp_path / "wt1"
    worktree.mkdir()
    (worktree / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    _checkpoint(worktree, "feat_wt-branch.md")
    assert hook.current_branch(worktree) == "feat/wt-branch"
    assert hook.handle({"source": "compact", "cwd": str(worktree)}) is not None


def test_kill_switch_disables_the_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _repo(tmp_path)
    _checkpoint(root, "feat_x-1.md")
    monkeypatch.setenv("IGX_TOKEN_HOOKS", "0")
    assert hook.handle({"source": "compact", "cwd": str(root)}) is None


def test_main_always_exits_zero_even_on_garbage_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for stdin in ("", "not json", "[1, 2]", '{"cwd": 5}', "\x00\x01"):
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
        assert hook.main() == 0
    capsys.readouterr()


def test_main_prints_valid_json_for_a_real_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _repo(tmp_path)
    _checkpoint(root, "feat_x-1.md")
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"source": "compact", "cwd": str(root)})))
    assert hook.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["hookSpecificOutput"]["hookEventName"] == "SessionStart"


def test_handler_is_fast(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _checkpoint(root, "feat_x-1.md")
    started = time.perf_counter()
    for _ in range(20):
        hook.handle({"source": "compact", "cwd": str(root)})
    assert (time.perf_counter() - started) / 20 < 0.05


def _context(out: dict[str, object] | None) -> str:
    assert out is not None
    return out["hookSpecificOutput"]["additionalContext"]  # type: ignore[index]


def test_dashed_name_written_by_sessions_is_found(tmp_path: Path) -> None:
    root = _repo(tmp_path, "claude/t-igx-514-routing-rules-82d595")
    _checkpoint(root, "claude-t-igx-514-routing-rules-82d595.md")
    out = hook.handle({"source": "compact", "cwd": str(root)})
    assert "claude-t-igx-514-routing-rules-82d595.md" in _context(out)


def test_task_key_finds_a_checkpoint_named_differently_from_the_branch(tmp_path: Path) -> None:
    root = _repo(tmp_path, "claude/t-igx-517-gk-order-panel")
    _checkpoint(root, "t-igx-517-gk-order-panel.md")
    _checkpoint(root, "t-igx-5170-other-task.md")  # different key, must not count
    _checkpoint(root, "t-igx-51-other-task.md")
    out = hook.handle({"source": "compact", "cwd": str(root)})
    assert "checkpoints/t-igx-517-gk-order-panel.md" in _context(out)


def test_exact_branch_name_wins_over_other_files_with_the_same_key(tmp_path: Path) -> None:
    root = _repo(tmp_path, "claude/t-igx-517-gk-order-panel")
    _checkpoint(root, "t-igx-517-old-plan.md")
    _checkpoint(root, "claude_t-igx-517-gk-order-panel.md")
    out = hook.handle({"source": "compact", "cwd": str(root)})
    assert "claude_t-igx-517-gk-order-panel.md" in _context(out)


def test_ambiguous_task_key_gives_no_pointer(tmp_path: Path) -> None:
    root = _repo(tmp_path, "claude/t-igx-517-gk-order-panel")
    _checkpoint(root, "t-igx-517-part-a.md")
    _checkpoint(root, "T-IGX-517-part-b.md")
    assert hook.handle({"source": "compact", "cwd": str(root)}) is None


def test_checkpoint_of_another_task_is_never_used(tmp_path: Path) -> None:
    root = _repo(tmp_path, "claude/t-igx-517-gk-order-panel")
    _checkpoint(root, "t-igx-516-offer-choice.md")
    _checkpoint(root, "fix_devos-token-budget-map.md")
    assert hook.handle({"source": "compact", "cwd": str(root)}) is None


def test_branch_without_a_task_key_needs_the_exact_name(tmp_path: Path) -> None:
    root = _repo(tmp_path, "fix/devos-token-budget-map")
    _checkpoint(root, "t-igx-517-gk-order-panel.md")
    assert hook.handle({"source": "compact", "cwd": str(root)}) is None
    _checkpoint(root, "fix-devos-token-budget-map.md")
    assert "fix-devos-token-budget-map.md" in _context(hook.handle({"source": "compact", "cwd": str(root)}))


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("igx/t-igx-103-token-economy", "t-igx-103"),
        ("feat/T-IGX-87-x", "t-igx-87"),
        ("T-IGX-103-A", "t-igx-103"),
        ("t-igx-0103", "t-igx-103"),
        ("xt-igx-103", None),
        ("tigx103", None),
        ("development", None),
    ],
)
def test_task_key_extraction(name: str, key: str | None) -> None:
    assert hook.task_key(name) == key


def test_session_id_checkpoint_wins_on_a_shared_branch(tmp_path: Path) -> None:
    root = _repo(tmp_path, "development")
    _checkpoint(root, "development.md")
    _checkpoint(root, "abc-123.md")
    out = hook.handle({"source": "compact", "cwd": str(root), "session_id": "abc-123"})
    assert ".tmp/checkpoints/abc-123.md" in _context(out)
    other = hook.handle({"source": "compact", "cwd": str(root), "session_id": "zzz"})
    assert ".tmp/checkpoints/development.md" in _context(other)


def test_session_id_cannot_escape_the_checkpoint_directory(tmp_path: Path) -> None:
    root = _repo(tmp_path, "development")
    (root / "secret.md").write_text("x", encoding="utf-8")
    assert hook.handle({"source": "compact", "cwd": str(root), "session_id": "../../secret"}) is None


SPEC = "docs/project/maintainers/delivery-specifications/ANY_NEW_SPEC.md"


def _active_plan(root: Path, first_line: str, owner: str = "") -> None:
    plan = root / "agent-env" / "plans" / "RUN.md"
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text(f"{first_line}\n\n- [ ] step one\n", encoding="utf-8")
    active = root / ".tmp" / "session" / "autonomy" / "active-plan"
    active.parent.mkdir(parents=True, exist_ok=True)
    active.write_text(str(plan) + "\n", encoding="utf-8")
    if owner:
        (active.parent / "stop-state.json").write_text(json.dumps({"owner": owner}), encoding="utf-8")


def test_resume_names_the_active_plan_and_its_delivery_specification(tmp_path: Path) -> None:
    """Compaction or resume keeps the chosen specification: the durable goal record points at it."""
    root = _repo(tmp_path)
    _active_plan(root, f"Specification: `{SPEC}`", owner="s-1")
    _checkpoint(root, "feat_x-1.md")
    for source in ("compact", "resume"):
        out = hook.handle({"source": source, "cwd": str(root), "session_id": "s-1"})
        assert out is not None
        context = out["hookSpecificOutput"]["additionalContext"]  # type: ignore[index]
        assert SPEC in context and "agent-env/plans/RUN.md" in context
        assert "do not select another document" in context
        assert ".tmp/checkpoints/feat_x-1.md" in context
    assert hook.handle({"source": "startup", "cwd": str(root), "session_id": "s-1"}) is None  # new order


def test_plan_of_another_session_or_unbound_plan_is_not_pointed_at(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _active_plan(root, f"Specification: `{SPEC}`", owner="s-1")
    assert hook.handle({"source": "resume", "cwd": str(root), "session_id": "s-2"}) is None
    assert hook.handle({"source": "resume", "cwd": str(root)}) is None
    _active_plan(root, f"Specification: `{SPEC}`")
    (root / ".tmp" / "session" / "autonomy" / "stop-state.json").unlink(missing_ok=True)
    assert hook.handle({"source": "resume", "cwd": str(root), "session_id": "s-1"}) is None


def test_active_plan_without_specification_line_is_named_alone(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _active_plan(root, "# Unit task plan", owner="s-1")
    out = hook.handle({"source": "compact", "cwd": str(root), "session_id": "s-1"})
    assert out is not None
    context = out["hookSpecificOutput"]["additionalContext"]  # type: ignore[index]
    assert "agent-env/plans/RUN.md" in context and "specification" not in context.lower()
