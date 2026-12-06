# © Artur Czarnecki. All rights reserved.
"""PreToolUse hook on ``Read``: advisory nudge before a whole-file read of a long file (T-IGX-103-B).

Advisory only. It never blocks a tool, never returns a permission decision and always exits 0.
When ``Read`` targets a file with more than ``IGX_READ_MAX_LINES`` lines (default 400) and sets
neither ``offset`` nor ``limit``, it adds ONE short line of context: prefer ``Grep`` or ``Read``
with ``offset``/``limit``. Complements ``igx_read_guard.py``, which denies only much larger reads.

Counting is cheap and capped: it stops at the threshold + 1 lines. Missing files, binary files,
other tools and malformed input produce no output. ``IGX_TOKEN_HOOKS=0`` switches the hook off.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from igx_compact_pointer import hooks_disabled  # noqa: E402

DEFAULT_MAX_LINES = 400
CHUNK_BYTES = 64 * 1024
SNIFF_BYTES = 4096


def max_lines() -> int:
    try:
        value = int(os.environ.get("IGX_READ_MAX_LINES", ""))
    except ValueError:
        return DEFAULT_MAX_LINES
    return value if value > 0 else DEFAULT_MAX_LINES


def count_lines_capped(path: Path, cap: int) -> int | None:
    """Number of lines in ``path``, counting stops at ``cap``; ``None`` for unreadable or binary files."""
    try:
        total = 0
        with path.open("rb") as handle:
            head = handle.read(SNIFF_BYTES)
            if b"\0" in head:
                return None
            total += head.count(b"\n")
            while total < cap:
                chunk = handle.read(CHUNK_BYTES)
                if not chunk:
                    break
                total += chunk.count(b"\n")
        return min(total, cap)
    except OSError:
        return None


def handle(payload: dict[str, Any]) -> dict[str, Any] | None:
    if hooks_disabled() or payload.get("tool_name") != "Read":
        return None
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return None
    if tool_input.get("offset") is not None or tool_input.get("limit") is not None:
        return None
    file_path = tool_input.get("file_path")
    if not isinstance(file_path, str) or not file_path:
        return None
    threshold = max_lines()
    count = count_lines_capped(Path(file_path), threshold + 1)
    if count is None or count <= threshold:
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "additionalContext": (
                f"File has {threshold}+ lines; prefer Grep or Read with offset/limit over a whole-file read."
            ),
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
