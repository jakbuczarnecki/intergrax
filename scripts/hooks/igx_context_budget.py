# © Artur Czarnecki. All rights reserved.
"""PostToolUse hook: advisory warning when the session context nears its window (T-IGX-103-A).

Advisory only. It never blocks a tool, never rewrites tool output and always exits 0. It reads the
tail of the session transcript, takes the context size of the latest assistant message
(``input + cache_creation + cache_read`` tokens) and, when it passes 70% or 90% of the window, adds
ONE reminder per threshold per session,
re-armed when the context falls below 70% again (after compaction). Adapted from the Motiva OS context-budget hook.

Enforcement class:

* **delayed telemetry**: the figure comes from the previous model request;
* **advisory**: nothing stops the agent from ignoring it;
* **not** a cost cap and says nothing about subscription limits.

Window: ``IGX_CONTEXT_WINDOW_TOKENS``, else ``CLAUDE_CODE_AUTO_COMPACT_WINDOW``, else 200000. The team settings
use 200000 (T-IGX-142-A; 120000 caused autocompact thrashing), so the default and the team value agree.
``IGX_TOKEN_HOOKS=0`` switches the hook off.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from igx_compact_pointer import find_repo_root, hooks_disabled  # noqa: E402

DEFAULT_WINDOW = 200_000
THRESHOLDS = (0.7, 0.9)
TAIL_BYTES = 512 * 1024
STATE_DIR = Path(".tmp") / "token-economy" / "hook-state"
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def window_tokens() -> int:
    for key in ("IGX_CONTEXT_WINDOW_TOKENS", "CLAUDE_CODE_AUTO_COMPACT_WINDOW"):
        try:
            value = int(os.environ.get(key, ""))
        except ValueError:
            continue
        if value >= 50_000:
            return value
    return DEFAULT_WINDOW


def latest_context(transcript: Path) -> int | None:
    """Context tokens of the latest real assistant message in the tail of ``transcript``."""
    try:
        size = transcript.stat().st_size
        with transcript.open("rb") as handle:
            handle.seek(max(0, size - TAIL_BYTES))
            chunk = handle.read()
    except OSError:
        return None
    lines = chunk.decode("utf-8", errors="replace").splitlines()
    if size > TAIL_BYTES and lines:
        lines = lines[1:]  # the first line of a tail read is usually cut in half
    for line in reversed(lines):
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
        return sum(
            int(usage.get(key) or 0)
            for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
    return None


def crossed_threshold(context: int, window: int) -> float | None:
    """The highest threshold passed by ``context``, or ``None``."""
    ratio = context / window
    passed = [t for t in THRESHOLDS if ratio >= t]
    return max(passed) if passed else None


def _state_path(root: Path, session_id: str) -> Path | None:
    name = SAFE_NAME.sub("_", session_id).strip("._")
    if not name:
        return None
    directory = (root / STATE_DIR).resolve()
    if root.resolve() not in directory.parents:
        return None
    path = (directory / f"{name}.json").resolve()
    return path if path.parent == directory else None


def _already_warned(path: Path) -> float:
    try:
        return float(json.loads(path.read_text(encoding="utf-8")).get("warned", 0))
    except (OSError, ValueError, AttributeError):
        return 0.0


def message_for(threshold: float, context: int, window: int) -> str:
    used = f"{context // 1000}k of {window // 1000}k ({round(context / window * 100)}%)"
    if threshold >= 0.9:
        return (
            f"Session context ~{used}. Write the task checkpoint now "
            "(`.tmp/checkpoints/<session_id>.md`: state, SHA, open issues, next step) "
            "and continue after auto-compaction; an orchestrator hands off only per "
            "agent-env/rules/intergrax-orchestrator-handoff.md."
        )
    return (
        f"Session context ~{used}. Close the current step and avoid speculative reads; "
        "write the checkpoint when the step ends."
    )


def handle(payload: dict[str, Any]) -> dict[str, Any] | None:
    if hooks_disabled():
        return None
    transcript = payload.get("transcript_path")
    session_id = str(payload.get("session_id") or "")
    cwd = payload.get("cwd")
    if not transcript or not session_id or not cwd:
        return None
    context = latest_context(Path(str(transcript)))
    if context is None:
        return None
    window = window_tokens()
    threshold = crossed_threshold(context, window)
    root = find_repo_root(Path(str(cwd)))
    if root is None:
        return None
    state = _state_path(root, session_id)
    if threshold is None:
        if state is not None and state.is_file():
            state.unlink(missing_ok=True)  # re-arm after compaction
        return None
    if state is None or _already_warned(state) >= threshold:
        return None
    try:
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({"warned": threshold}), encoding="utf-8")
    except OSError:
        return None  # if the state cannot be kept, stay silent rather than repeat every call
    return {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": message_for(threshold, context, window),
        }
    }


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        output = handle(payload if isinstance(payload, dict) else {})
        if output is not None:
            sys.stdout.write(json.dumps(output))
    except Exception:  # an advisory helper must never break a session
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
