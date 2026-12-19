# © Artur Czarnecki. All rights reserved.
"""The team .claude/settings.json gains token-economy settings without losing any existing key (T-IGX-103-B)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "team_settings_base.json"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


TEAM = _load(ROOT / ".claude" / "settings.json")
BASE = _load(FIXTURE)
# Pre-existing keys whose value changes. Empty since T-IGX-142-A restored the 200000 window (T-IGX-103-C OD-1 reverted).
DOCUMENTED_CHANGES: set[str] = set()


def test_untouched_keys_are_identical_to_the_frozen_base() -> None:
    for key in BASE:
        if key not in {"env", "hooks"}:
            assert TEAM[key] == BASE[key], key
    for key in ("permissions", "attribution", "plansDirectory", "skillOverrides"):
        assert TEAM[key] == BASE[key]


def test_existing_env_and_hooks_are_preserved_and_extended() -> None:
    for key, value in BASE["env"].items():
        if key in DOCUMENTED_CHANGES:
            continue
        assert TEAM["env"][key] == value
    assert set(TEAM["env"]) >= set(BASE["env"])
    # Package C: the SessionStart epoch hook and PostCompact are replaced by the reconcile SessionStart digest.
    replaced = {"SessionStart", "PostCompact"}
    for event, groups in BASE["hooks"].items():
        if event in replaced:
            continue
        for group in groups:
            assert group in TEAM["hooks"][event], event


def test_auto_compact_window_is_restored_to_200k() -> None:
    # T-IGX-142-A: 120000 made sessions re-compact within a few turns (thrashing); 200000 is the team value again.
    assert BASE["env"]["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "200000"
    assert TEAM["env"]["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "200000"


def test_env_values_follow_od2() -> None:
    env = TEAM["env"]
    assert env["BASH_MAX_OUTPUT_LENGTH"] == "5000"
    assert env["MAX_MCP_OUTPUT_TOKENS"] == "10000"
    assert env["ENABLE_TOOL_SEARCH"] == "true"


def test_new_hooks_are_present_with_expected_matchers() -> None:
    hooks = TEAM["hooks"]
    blob = {event: json.dumps(groups) for event, groups in hooks.items()}
    # Package C: context budget, compact pointer, read budget, handoff guard and reclaim hook are removed.
    for gone in ("igx_context_budget.py", "igx_compact_pointer.py", "igx_read_budget.py", "igx_orch_handoff_guard.py"):
        assert gone not in json.dumps(hooks), gone
    assert "igx_worktree_reclaim_hook.py" not in json.dumps(hooks)
    assert any(
        g.get("matcher") == "startup|resume|compact" and "igx_reconcile.py" in json.dumps(g)
        for g in hooks["SessionStart"]
    )
    assert "igx_reconcile.py" in json.dumps(hooks["SubagentStop"]) and set(hooks) == {
        "PreToolUse", "SessionStart", "SubagentStop", "Stop", "PostToolUse",
    }  # fmt: skip
    assert sum(len(g["hooks"]) for groups in hooks.values() for g in groups) == 6  # plan 3.7: 12 registrations to 6
    assert [g for g in hooks["PreToolUse"] if g.get("matcher") == "Read"] and "igx_read_guard.py" in blob["PreToolUse"]


def test_every_hook_command_references_an_existing_script() -> None:
    for groups in TEAM["hooks"].values():
        for group in groups:
            for hook in group["hooks"]:
                match = re.search(r"n='([^']+\.py)'", hook["command"])
                assert match, hook["command"]
                assert (ROOT / "scripts" / "hooks" / match.group(1)).is_file()


def test_test_log_hint_runs_inside_the_bash_guard_process() -> None:
    # A4: one process per shell call; the hint has no registration of its own.
    assert "igx_test_log_hint.py" not in json.dumps(TEAM["hooks"])
    bash = [g for g in TEAM["hooks"]["PreToolUse"] if g.get("matcher") == "Bash|PowerShell"]
    assert len(bash) == 1 and "igx_bash_guard.py" in json.dumps(bash[0])
    assert "if" not in bash[0]["hooks"][0]
