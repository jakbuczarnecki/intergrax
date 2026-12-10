"""Guard for roadmap orchestrator handoffs (T-IGX-147-A)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.hooks import igx_orch_handoff_guard as guard

ROOT = Path(__file__).resolve().parents[3]
START = "mcp__ccd_session__start_session"
HANDOFF = "mcp__ccd_session__hand_off_to_session"
REL = ".tmp/session/handoff/arch-freeze-20261205-0900.md"

VALID = """Specification: docs/project/maintainers/delivery-specifications/EXAMPLE.md
Plan: agent-env/plans/EXAMPLE_STATE.md
Predecessor: local_abc
Context-at-handoff: 158k
Compactions: 2
Post-compaction-context: 131k
Session-calls: 412
Progress:
- PR #901
- PR #905
- step PT-07 done
Delta:
- next step PT-08
"""


def _transcript(tmp_path: Path, context: int) -> Path:
    usage = {"input_tokens": 10, "cache_read_input_tokens": context - 10, "cache_creation_input_tokens": 0}
    record = {"type": "assistant", "message": {"model": "m", "usage": usage}}
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


def _payload(tmp_path: Path, tool: str, text: str | None, measured: int = 160_000, **extra: Any) -> dict[str, Any]:
    if text is not None:
        target = tmp_path / REL
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    tool_input = {"title": "Orchestrator successor: ARCH-FREEZE (handoff 4)", "prompt": f"Resume from {REL}", **extra}
    return {
        "tool_name": tool,
        "tool_input": tool_input,
        "cwd": str(tmp_path),
        "transcript_path": str(_transcript(tmp_path, measured)),
    }


def _decision(output: dict[str, Any] | None) -> str | None:
    return None if output is None else output["hookSpecificOutput"].get("permissionDecision")


def test_valid_handoff_file_passes() -> None:
    assert guard.validate_handoff(VALID) == []


def test_handoff_below_limits_lists_each_failure() -> None:
    early = VALID.replace("158k", "104k").replace("Compactions: 2", "Compactions: 0").replace("412", "9")
    errors = " ".join(guard.validate_handoff(early.replace("- step PT-07 done\n", "")))
    for word in ("Context-At-Handoff", "Compactions", "Session-Calls", "Progress lists 2"):
        assert word in errors


def test_handoff_file_too_long_or_missing_fields_fails() -> None:
    assert any("lines" in e for e in guard.validate_handoff(VALID + "- x\n" * 60))
    assert any("Plan" in e for e in guard.validate_handoff(VALID.replace("Plan:", "State:")))
    assert any("Specification" in e for e in guard.validate_handoff(VALID.replace("Specification:", "Roadmap:")))


def test_handoff_specification_outside_canonical_directory_fails() -> None:
    other = VALID.replace("maintainers/delivery-specifications/", "maintainers/qualification/")
    assert any("under docs/project/maintainers/delivery-specifications/" in e for e in guard.validate_handoff(other))


def test_handoff_specification_must_name_one_spec_file_of_the_directory() -> None:
    spec = "docs/project/maintainers/delivery-specifications/EXAMPLE.md"
    for bad in (
        "",
        "docs/project/maintainers/delivery-specifications/../qualification/X.md",
        "docs/project/maintainers/delivery-specifications/README.md",
        "docs/project/maintainers/delivery-specifications/sub/X.md",
    ):
        errors = guard.validate_handoff(VALID.replace(spec, bad))
        assert any("Specification must be" in e for e in errors), bad


def test_hand_off_to_session_and_fork_are_denied(tmp_path: Path) -> None:
    assert _decision(guard.handle(_payload(tmp_path, HANDOFF, VALID))) == "deny"
    assert _decision(guard.handle(_payload(tmp_path, START, VALID, context="fork"))) == "deny"


def test_start_without_or_with_bad_handoff_file_is_denied(tmp_path: Path) -> None:
    payload = _payload(tmp_path, START, None)
    payload["tool_input"]["prompt"] = "You are the ARCH-FREEZE orchestrator, continue."
    assert _decision(guard.handle(payload)) == "deny"
    assert _decision(guard.handle(_payload(tmp_path, START, None))) == "deny"
    bad = _payload(tmp_path, START, VALID.replace("Compactions: 2", "Compactions: 1"))
    assert _decision(guard.handle(bad)) == "deny"


def test_low_measured_context_is_denied_even_with_valid_file(tmp_path: Path) -> None:
    output = guard.handle(_payload(tmp_path, START, VALID, measured=102_000))
    assert _decision(output) == "deny"
    assert "measured context" in output["hookSpecificOutput"]["permissionDecisionReason"]  # type: ignore[index]


def test_valid_fresh_start_is_allowed_with_detach_reminder(tmp_path: Path) -> None:
    output = guard.handle(_payload(tmp_path, START, VALID, context="fresh"))
    assert output is not None and _decision(output) is None
    assert "detach_session" in output["hookSpecificOutput"]["additionalContext"]


ORDINARY_BRIEFS = (
    ("Audit PR 925", "Audit the fix for roadmap orchestrator sessions. They handed off to successor orchestrators."),
    ("Worker WP-3", "Implement WP-3, report DONE to the orchestrator; continue with the tests afterwards."),
    ("Worker WP-4", "You were started by the roadmap orchestrator. Continue the work in scripts/x.py."),
    ("Sign T-IGX-1-A", "You are the delegate signer. The orchestrator session relayed the Operator approval."),
    ("Fix orchestrator handoff bug", "Fix the bug."),
    ("New orchestrator API", "You are the new orchestrator API designer; continue from the draft."),
)


def test_worker_signer_and_auditor_briefs_are_not_touched() -> None:
    for title, prompt in ORDINARY_BRIEFS:
        for tool in (START, HANDOFF):
            payload = {"tool_name": tool, "tool_input": {"title": title, "prompt": prompt, "context": "fresh"}}
            assert guard.handle(payload) is None, title


def test_handoff_path_without_title_marker_is_denied(tmp_path: Path) -> None:
    payload = _payload(tmp_path, START, VALID, context="fresh")
    payload["tool_input"]["title"] = "ARCH-FREEZE lead 5"
    output = guard.handle(payload)
    assert _decision(output) == "deny"
    assert guard.MARKER in output["hookSpecificOutput"]["permissionDecisionReason"]  # type: ignore[index]


def test_marked_hand_off_to_session_is_denied() -> None:
    payload = {"tool_name": HANDOFF, "tool_input": {"title": "Orchestrator successor: EC", "remaining_plan": "x"}}
    assert _decision(guard.handle(payload)) == "deny"


def test_start_by_proposal_id_only_is_not_rechecked() -> None:
    assert guard.handle({"tool_name": START, "tool_input": {"proposal_id": "p_123"}}) is None


def test_ordinary_sessions_are_not_touched(tmp_path: Path) -> None:
    payload = {"tool_name": START, "tool_input": {"title": "Fix flaky test", "prompt": "Fix tests/unit/x.py"}}
    assert guard.handle(payload) is None
    assert guard.handle({"tool_name": "Bash", "tool_input": {"command": "ls"}}) is None
    assert guard.handle({}) is None


def test_hook_is_registered_for_both_tools() -> None:
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    groups = [g for g in settings["hooks"]["PreToolUse"] if "igx_orch_handoff_guard.py" in json.dumps(g)]
    assert len(groups) == 1
    assert set(groups[0]["matcher"].split("|")) == {START, HANDOFF}


def test_rules_carry_the_same_limits() -> None:
    rule = (ROOT / "agent-env" / "rules" / "intergrax-orchestrator-handoff.md").read_text(encoding="utf-8")
    core = (ROOT / "agent-env" / "rules" / "intergrax-core.md").read_text(encoding="utf-8")
    for text in (">= 150k", "two auto-compactions", ">= 120k", "150 assistant calls", "detach_session", guard.MARKER):
        assert text in rule
    # Agent-env rebuild C (intentional): core no longer points at the handoff rule; the goal lease replaces handoff.
    assert core
