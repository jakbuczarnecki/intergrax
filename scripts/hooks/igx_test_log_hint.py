# © Artur Czarnecki. All rights reserved.
"""PreToolUse hook on ``Bash``: advisory nudge for a ``pytest`` run without a log file (T-IGX-103-C).

Advisory only. It never blocks a tool, never returns a permission decision and always exits 0.
When a Bash command runs ``pytest`` and neither redirects its output (``>``), nor pipes it to
``tail``, nor uses ``tee``, it adds ONE short line of context: write the log under ``.tmp/`` and
read its tail. Other tools, other commands and malformed input produce no output.
``IGX_TOKEN_HOOKS=0`` switches the hook off.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from igx_compact_pointer import hooks_disabled  # noqa: E402

MESSAGE = "Test run without a log file; prefer `... > .tmp/session/<task>/pytest.log 2>&1` and read its tail."
LOG_MARKERS = (">", "| tail", "|tail", "tee")


def handle(payload: dict[str, Any]) -> dict[str, Any] | None:
    if hooks_disabled() or payload.get("tool_name") != "Bash":
        return None
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return None
    command = tool_input.get("command")
    if not isinstance(command, str) or "pytest" not in command:
        return None
    if any(marker in command for marker in LOG_MARKERS):
        return None
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": MESSAGE}}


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
