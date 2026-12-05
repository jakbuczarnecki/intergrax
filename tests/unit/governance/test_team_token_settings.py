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
    for event, groups in BASE["hooks"].items():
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
    assert "igx_context_budget.py" in blob["PostToolUse"]
    assert any(
        g.get("matcher") == "compact|resume" and "igx_compact_pointer.py" in json.dumps(g)
        for g in hooks["SessionStart"]
    )
    reads = [g for g in hooks["PreToolUse"] if g.get("matcher") == "Read" and "igx_read_budget.py" in json.dumps(g)]
    assert len(reads) == 1 and reads[0]["hooks"][0]["timeout"] == 10


def test_every_hook_command_references_an_existing_script() -> None:
    for groups in TEAM["hooks"].values():
        for group in groups:
            for hook in group["hooks"]:
                match = re.search(r"n='([^']+\.py)'", hook["command"])
                assert match, hook["command"]
                assert (ROOT / "scripts" / "hooks" / match.group(1)).is_file()


def test_test_log_hint_hook_is_wired_additively_on_bash() -> None:
    groups = [
        g for g in TEAM["hooks"]["PreToolUse"] if g.get("matcher") == "Bash" and "igx_test_log_hint.py" in json.dumps(g)
    ]
    assert len(groups) == 1 and groups[0]["hooks"][0]["timeout"] == 10
