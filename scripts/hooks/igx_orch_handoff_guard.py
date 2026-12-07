"""PreToolUse guard for roadmap orchestrator handoffs (T-IGX-147-A).

Matches ``start_session`` and ``hand_off_to_session`` (any MCP prefix). A call starts a successor roadmap
orchestrator only when it carries an explicit marker: the title prefix ``Orchestrator successor:`` or a
``.tmp/session/handoff/*.md`` path in the prompt. The rule makes the marker mandatory; free text that mentions an
orchestrator (worker, signer and auditor briefs) is never inspected. A successor call is denied if it

* is ``hand_off_to_session`` or ``start_session`` with ``context: "fork"`` (always a linked child);
* lacks the title prefix or names no handoff file, or the file is missing or fails the limits of
  ``agent-env/rules/intergrax-orchestrator-handoff.md``;
* is made while the measured context of the calling session is below ``MIN_CONTEXT``.

Delegation scope (T-IGX-012-A task-bounded autonomy): a brief (title, name, prompt, remaining_plan) that names a
mandate id (``M-NNN``) or an ``agent-env/plans/<name>.md`` file is allowed only for the session that executes that
plan: its checkout has an active plan with an unblocked open step owned by the calling ``session_id``, and every named
mandate is the plan's own ``Mandate:`` and every named plan file is that plan. Otherwise the call is denied (a
mandate or plan authorizes scope, it does not start work); ``initiation: "offer"`` (the Operator confirms a task they
named) is skipped. The check runs before the successor checks; it reuses the stop guard's active plan, no new state.

``start_session`` with only ``proposal_id`` is not re-checked: the call that created the proposal was. An
allowed start gets a reminder to call ``detach_session`` on the new session. Any other call, malformed input or
an internal error produces no output (the hook never blocks ordinary work). ``IGX_HOOKS=off`` switches it off.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

MIN_CONTEXT = 150_000
MIN_COMPACTIONS = 2
MIN_POST_COMPACTION = 120_000
MIN_CALLS = 150
MIN_PROGRESS = 3
MAX_LINES = 60
TAIL_BYTES = 2 * 1024 * 1024

MARKER = "Orchestrator successor:"
_HANDOFF_PATH = re.compile(r"\.tmp[\\/]session[\\/]handoff[\\/][\w.\-\\/]+\.md")
_MANDATE_REF = re.compile(r"\bM-\d{3,}\b")
_PLAN_REF = re.compile(r"agent-env[\\/]plans[\\/][\w.\-]+\.md")
_PLAN_MANDATE = re.compile(r"^Mandate:\s*governance/mandates/(M-\d{3,})\.yaml\s*$", re.MULTILINE)
_FIELD = re.compile(r"^(?P<key>[A-Za-z-]+):\s*(?P<value>.*)$")
_NUMBER = re.compile(r"(\d+(?:\.\d+)?)\s*([kK]?)")


def tool_kind(name: str) -> str | None:
    base = name.rsplit("__", 1)[-1]
    return base if base in ("start_session", "hand_off_to_session") else None


def has_marker(tool_input: dict[str, Any]) -> bool:
    return str(tool_input.get("title") or "").strip().lower().startswith(MARKER.lower())


def _brief(tool_input: dict[str, Any]) -> str:
    return " ".join(str(tool_input.get(k) or "") for k in ("prompt", "remaining_plan"))


def is_successor_orchestrator(tool_input: dict[str, Any]) -> bool:
    return has_marker(tool_input) or bool(_HANDOFF_PATH.search(_brief(tool_input)))


def _number(value: str) -> int | None:
    match = _NUMBER.search(value)
    if not match:
        return None
    number = float(match.group(1))
    return int(number * 1000) if match.group(2) else int(number)


def validate_handoff(text: str) -> list[str]:
    """Return the failed limits of a handoff file; empty when it is valid."""
    lines = text.splitlines()
    errors: list[str] = []
    if len(lines) > MAX_LINES:
        errors.append(f"handoff file has {len(lines)} lines (max {MAX_LINES})")
    fields: dict[str, str] = {}
    progress = 0
    section = ""
    for line in lines:
        match = _FIELD.match(line.strip())
        if match and not line.startswith((" ", "-")):
            section = match.group("key").lower()
            fields[section] = match.group("value").strip()
            continue
        if section == "progress" and line.strip().startswith("- ") and line.strip()[2:].strip():
            progress += 1
    for key in ("roadmap", "state-file", "predecessor", "delta"):
        if key not in fields:
            errors.append(f"missing field {key.title()}")
    limits = (
        ("context-at-handoff", MIN_CONTEXT),
        ("compactions", MIN_COMPACTIONS),
        ("post-compaction-context", MIN_POST_COMPACTION),
        ("session-calls", MIN_CALLS),
    )
    for key, minimum in limits:
        value = _number(fields.get(key, ""))
        if value is None:
            errors.append(f"missing field {key.title()}")
        elif value < minimum:
            errors.append(f"{key.title()} {value} below {minimum}")
    if progress < MIN_PROGRESS:
        errors.append(f"Progress lists {progress} results (min {MIN_PROGRESS})")
    return errors


def latest_context(transcript: Path) -> int | None:
    try:
        size = transcript.stat().st_size
        with transcript.open("rb") as handle:
            handle.seek(max(0, size - TAIL_BYTES))
            chunk = handle.read()
    except OSError:
        return None
    for line in reversed(chunk.decode("utf-8", errors="replace").splitlines()):
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("type") != "assistant":
            continue
        message = record.get("message") or {}
        usage = message.get("usage")
        if not isinstance(usage, dict) or message.get("model") == "<synthetic>":
            continue
        keys = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        return sum(int(usage.get(key) or 0) for key in keys)
    return None


def _roots(payload: dict[str, Any]) -> list[Path]:
    roots = [Path(str(payload.get("cwd") or "."))]
    project = os.environ.get("CLAUDE_PROJECT_DIR")
    if project:
        roots.append(Path(project))
    return roots


def _deny(reason: str) -> dict[str, Any]:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


def _stop_guard():
    """``igx_stop_guard`` loaded by file path next to this hook (its active plan is the delegation scope)."""
    import importlib.util

    name = "igx_orch_handoff_stop_guard"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parent / "igx_stop_guard.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"stop guard not found at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _checkout(start: Path) -> Path | None:
    here = start.resolve()
    return next((p for p in [here, *here.parents] if (p / ".git").exists()), None)


def _own_plan(payload: dict[str, Any]) -> tuple[str, str] | None:
    """``(plan file name, mandate id or "")`` of the plan the calling session executes, else None."""
    session = str(payload.get("session_id") or "").strip()
    cwd = payload.get("cwd")
    if not session or not isinstance(cwd, str) or not cwd.strip():
        return None
    root = _checkout(Path(cwd))
    if root is None:
        return None
    guard = _stop_guard()
    if not (root / guard.ACTIVE).is_file():
        return None
    loaded = guard.read_plan(root)
    if loaded is None or not loaded[0].is_file() or not guard._open_unblocked(loaded[0], loaded[1]):
        return None
    if str(guard._load_state(root).get("owner") or "") != session:
        return None
    found = _PLAN_MANDATE.search(loaded[0].read_text(encoding="utf-8", errors="replace"))
    return loaded[0].name, found.group(1) if found else ""


def delegation_denial(payload: dict[str, Any], tool_input: dict[str, Any]) -> dict[str, Any] | None:
    """Deny a brief that names a mandate or plan the calling session does not execute (T-IGX-012-A)."""
    if str(tool_input.get("initiation") or "").lower() == "offer":
        return None
    text = " ".join(str(tool_input.get(k) or "") for k in ("title", "name", "prompt", "remaining_plan"))
    mandates = sorted(set(_MANDATE_REF.findall(text)))
    plans = sorted({Path(m.replace("\\", "/")).name for m in _PLAN_REF.findall(text)})
    if not mandates and not plans:
        return None
    own = _own_plan(payload)
    if own is not None:
        plan_name, mandate = own
        if all(m == mandate for m in mandates) and all(p == plan_name for p in plans):
            return None
    refs = ", ".join(mandates + plans)
    mine = f"plan {own[0]}" + (f" (mandate {own[1]})" if own[1] else "") if own else "no active plan"
    return _deny(
        f"Delegation scope: the brief names {refs}, this session executes {mine}. A mandate or plan authorizes "
        "scope and does not start work; only the session that executes that plan (igx_stop_guard.py start) delegates "
        'it. If the Operator asked for this exact session in their latest message, use initiation "offer".'
    )


def handle(payload: dict[str, Any]) -> dict[str, Any] | None:
    kind = tool_kind(str(payload.get("tool_name") or ""))
    tool_input = payload.get("tool_input")
    if kind is None or not isinstance(tool_input, dict):
        return None
    only_proposal = kind == "start_session" and tool_input.get("proposal_id") and not tool_input.get("prompt")
    if not only_proposal:
        denial = delegation_denial(payload, tool_input)
        if denial:
            return denial
    if not is_successor_orchestrator(tool_input):
        return None
    rule = "See agent-env/rules/intergrax-orchestrator-handoff.md."
    if kind == "hand_off_to_session" or tool_input.get("context") == "fork":
        return _deny(f"A successor orchestrator must be a top-level session, not a fork or hand-off. {rule}")
    if not has_marker(tool_input):
        return _deny(f"A successor orchestrator title must start with '{MARKER}'. {rule}")
    match = _HANDOFF_PATH.search(str(tool_input.get("prompt") or ""))
    if not match:
        return _deny(f"Successor orchestrator prompt names no .tmp/session/handoff/*.md file. {rule}")
    path = next((root / match.group(0) for root in _roots(payload) if (root / match.group(0)).is_file()), None)
    if path is None:
        return _deny(f"Handoff file {match.group(0)} not found. {rule}")
    errors = validate_handoff(path.read_text(encoding="utf-8", errors="replace"))
    transcript = payload.get("transcript_path")
    context = latest_context(Path(str(transcript))) if transcript else None
    if context is not None and context < MIN_CONTEXT:
        errors.append(f"measured context {context} below {MIN_CONTEXT}: keep working, let auto-compaction run")
    if errors:
        return _deny("Handoff not allowed: " + "; ".join(errors) + f". {rule}")
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "additionalContext": (
                "Successor orchestrator: call detach_session with the new session id in the next call and check "
                "get_session shows detached: true; otherwise stop with ESCALATION. " + rule
            ),
        }
    }


def main() -> int:
    if os.environ.get("IGX_HOOKS", "").lower() == "off":
        return 0
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        output = handle(payload if isinstance(payload, dict) else {})
        if output:
            sys.stdout.write(json.dumps(output))
    except Exception:  # noqa: BLE001 - a hook error must never block the session
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
