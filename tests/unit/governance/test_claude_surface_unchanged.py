# © Artur Czarnecki. All rights reserved.
"""The Cursor software factory must not leak into the Claude Code surface.

Two layers: isolation checks (no factory token in Claude files, Claude Stop hook intact, generated Claude files equal
the committed ones) and pinned git object hashes of the Claude autonomy surface.

Updating a pin: only when the Claude autonomy surface is changed on purpose. Run
`git rev-parse HEAD:<path>` after committing the change, replace the hash below in the same PR and name the change in
that PR's ticket. A pin failing without such a change means a Cursor-side edit leaked into the Claude surface.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CLAUDE = ROOT / ".claude"
FACTORY_TOKENS = ("igx_factory", "igx_factory_stop", "igx_factory_supervisor", "igx_test_lock", "igx-factory.mdc")

# git object ids (blob for a file, tree for a directory) recorded at the factory base c98d9ac0b, verified equal there.
# T-IGX-100-A W1.1 (intentional): intergrax-core.md moved to LF and trimmed to fit the L0 budget. Both pins were
# already stale before W1; deliberate governance edits since the factory base c98d9ac0b, none a Cursor-factory leak:
#  - agent-env/agents (igx-implementer.md): 72ebc39bc, canonical _wt worktree layout wording (T-IGX-058-E), intended.
#  - intergrax-core.md: 4fee5920c (coordination/ search exclusion, EOL churn), 9004a3016 (SDD File Exchange v1.4),
#    72ebc39bc (_wt layout), all intended governance changes.
CLAUDE_SURFACE_PINS = {
    # T-IGX-144-A (intentional): block a closing Operator question once under an active plan, 04f8ecec -> 6a99be23.
    "scripts/hooks/igx_stop_guard.py": "6a99be2359bae526e16f58e7af467674711068fb",
    # T-IGX-123-A (intentional): autonomous push of the own branch and PR creation; header comment only.
    "governance/agent-control-plane": "41341475189338a662ede4ef9f20c1148561d55e",
    # T-IGX-123-A (intentional): role_registry.yaml header comment re-pinned, e8d5614f -> 4284054a.
    "governance/TRUSTED_POLICY_PIN.yaml": "4284054ac1c24b26218b5df00affd834716281e2",
    "agent-env/skills/igx-run-plan": "133a218aa44f0489c84bcac3b4199a709bf2cb5d",
    # T-IGX-123-A (intentional): orchestrator pushes a committed sub-agent branch and opens its PR.
    # T-IGX-144-A (intentional): standing directives, DECISION: line, narrowed escalation types, 3b119a41 -> 761001a9.
    "agent-env/skills/igx-autonomy": "761001a9660724752e3af87295f1da58ff1ac1dd",
    # OD-SDD-MODEL-NEUTRAL-01: intentional shared model-selection rule and native role profile correction.
    # Operator decision 2026-12-04 (intentional): Test budget allows 10 concurrent pytest runs, 2c8d6830 -> 3c8479af.
    # T-IGX-123-A (intentional): push and PR after the gate, merge stays human, 3c8479af -> 2cb2d35a.
    # T-IGX-151-A (intentional): decide answered choices, narrowed escalation types, merged with development.
    "agent-env/rules/intergrax-core.md": "705643f22680725f8dab26ba40d0ae67185349ee",
    # T-IGX-123-A (intentional): igx-implementer may push its own branch and open the PR.
    "agent-env/agents": "6b44e056945d38334d508bd00f5b85c814774bbd",
    # T-IGX-116-A (intentional): 0b9c78236 (PR 835, token economy rollout) changed this blob, 77cac162 -> 83348068.
    # T-IGX-142-A (intentional): CLAUDE_CODE_AUTO_COMPACT_WINDOW restored to 200000, 83348068 -> f11040ae.
    ".claude/settings.json": "372de51a61dd70662003a000bb88e6a3bb12d495",
}


def _norm(text: str) -> str:
    return text.replace("\r\n", "\n")


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)  # noqa: S603, S607


def _load_sync():  # noqa: ANN202
    spec = importlib.util.spec_from_file_location("sync_agent_env_iso", ROOT / "scripts/governance/sync_agent_env.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_claude_settings_do_not_reference_factory_scripts() -> None:
    text = (CLAUDE / "settings.json").read_text(encoding="utf-8")
    for token in FACTORY_TOKENS[:4]:
        assert token not in text


def test_no_claude_file_mentions_the_factory() -> None:
    skip_dirs = frozenset({"worktrees", "pytest-cache", ".pytest_cache"})
    files = [
        p for p in CLAUDE.rglob("*") if p.is_file() and not skip_dirs.intersection(p.relative_to(CLAUDE).parts)
    ] + [ROOT / "CLAUDE.md"]
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for token in ("igx-factory.mdc", "igx_factory"):
            assert token not in text, f"{path.relative_to(ROOT)} mentions {token}"


def test_claude_stop_hook_is_still_the_stop_guard() -> None:
    settings = json.loads((CLAUDE / "settings.json").read_text(encoding="utf-8"))
    commands = [hook["command"] for group in settings["hooks"]["Stop"] for hook in group["hooks"]]
    assert any("igx_stop_guard.py" in command for command in commands)
    assert not any("factory" in command for command in commands)


def test_generated_claude_targets_equal_committed_files() -> None:
    expected = _load_sync().expected_files()
    claude_targets = {path: text for path, text in expected.items() if CLAUDE in path.parents}
    assert claude_targets
    for path, text in claude_targets.items():
        assert path.is_file(), f"missing {path.relative_to(ROOT)}"
        assert _norm(path.read_text(encoding="utf-8")) == _norm(text), path.relative_to(ROOT)


def test_cursor_stop_hook_is_not_the_claude_guard() -> None:
    hooks = json.loads((ROOT / ".cursor" / "hooks.json").read_text(encoding="utf-8"))["hooks"]
    (stop,) = hooks.get("stop", [])
    assert stop["command"] == "scripts/hooks/igx_sdd_cursor_stop.cmd"
    assert "igx_stop_guard.py" not in stop["command"]
    assert "beforeShellExecution" in hooks


def test_claude_autonomy_surface_matches_pinned_git_hashes() -> None:
    if _git("rev-parse", "--is-inside-work-tree").stdout.strip() != "true":
        pytest.skip("not a git checkout")
    for path, pin in CLAUDE_SURFACE_PINS.items():
        committed = _git("rev-parse", f"HEAD:{path}")
        assert committed.returncode == 0, f"{path} is missing from HEAD: {committed.stderr.strip()}"
        assert committed.stdout.strip() == pin, f"{path} differs from its pin (see the update procedure in the header)"
        dirty = _git("status", "--porcelain", "--", path).stdout.strip()
        assert not dirty, f"{path} has uncommitted changes: {dirty}"


def test_pins_cover_every_claude_autonomy_entry_point() -> None:
    assert "scripts/hooks/igx_stop_guard.py" in CLAUDE_SURFACE_PINS
    assert any(path.startswith("governance/agent-control-plane") for path in CLAUDE_SURFACE_PINS)
    assert ".claude/settings.json" in CLAUDE_SURFACE_PINS
    assert all(len(pin) == 40 for pin in CLAUDE_SURFACE_PINS.values())
