# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import json
from pathlib import Path

from scripts.claude import apply_local_profile as alp

PROFILES = Path(__file__).resolve().parents[3] / "scripts" / "claude" / "profiles"


def test_profile_files_are_valid_and_hooks_are_advisory() -> None:
    profile = json.loads((PROFILES / "token-economy.settings.json").read_text(encoding="utf-8"))
    assert set(profile) == {"env", "hooks"}
    # Package C: the context budget and the compact pointer are removed; the profile keeps only env settings.
    assert profile["hooks"] == {}
    blob = json.dumps(profile)
    assert "igx_context_budget.py" not in blob and "igx_compact_pointer.py" not in blob
    assert "permissions" not in blob and "model" not in profile["env"]
    empty = json.loads((PROFILES / "mcp-empty.json").read_text(encoding="utf-8"))
    assert empty == {"mcpServers": {}}


def test_merge_is_additive_and_idempotent() -> None:
    local = {
        "permissions": {"allow": ["Bash(git status)"]},
        "env": {"BASH_MAX_OUTPUT_LENGTH": "5000"},
        "hooks": {"Stop": [{"hooks": [{"type": "command", "command": "keep"}]}]},
    }
    profile = {
        "env": {"BASH_MAX_OUTPUT_LENGTH": "10000", "ENABLE_TOOL_SEARCH": "true"},
        "hooks": {"PostToolUse": [{"hooks": [{"type": "command", "command": "ctx"}]}]},
    }
    merged, added = alp.merge(local, profile)
    assert merged["permissions"] == local["permissions"]
    assert merged["env"]["BASH_MAX_OUTPUT_LENGTH"] == "5000"  # existing value kept
    assert merged["env"]["ENABLE_TOOL_SEARCH"] == "true"
    assert merged["hooks"]["Stop"] == local["hooks"]["Stop"]
    assert added == ["env.ENABLE_TOOL_SEARCH", "hooks.PostToolUse"]
    again, added_again = alp.merge(merged, profile)
    assert again == merged and added_again == []


def test_apply_backs_up_and_rollback_restores(tmp_path: Path) -> None:
    target = tmp_path / "settings.local.json"
    original = {"permissions": {"allow": ["Read"]}}
    target.write_text(json.dumps(original), encoding="utf-8")
    assert alp.main([str(target), "--check"]) == 0
    assert json.loads(target.read_text(encoding="utf-8")) == original
    assert alp.main([str(target)]) == 0
    applied = json.loads(target.read_text(encoding="utf-8"))
    assert applied["permissions"] == original["permissions"] and "env" in applied
    assert len(alp.backups(target)) == 1
    assert alp.main([str(target), "--rollback"]) == 0
    assert json.loads(target.read_text(encoding="utf-8")) == original


def test_rollback_removes_a_file_that_did_not_exist(tmp_path: Path) -> None:
    target = tmp_path / ".claude" / "settings.local.json"
    assert alp.main([str(target)]) == 0
    assert target.is_file() and len(alp.backups(target)) == 1
    assert alp.main([str(target), "--rollback"]) == 0
    assert not target.exists() and alp.backups(target) == []
