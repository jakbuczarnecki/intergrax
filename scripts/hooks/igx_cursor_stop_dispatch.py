# © Artur Czarnecki. All rights reserved.
"""The one Cursor ``stop`` hook: an SDD enrollment keeps its continuation, otherwise the goal reconcile decides.

``igx_reconcile.live_stop`` judges the goal records owned by the Cursor conversation (the lease owner is the
``conversation_id``); a refusal becomes ``followup_message``. A status other than ``completed``, a foreign conversation
and any failure of this code allow the stop: a broken hook never traps a conversation.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def decide(payload: dict) -> dict:
    """Stop result for one Cursor payload: ``{}`` allows, ``{"followup_message": ...}`` continues."""
    try:
        import igx_sdd_cursor_stop as sdd_stop  # noqa: PLC0415

        sdd_result = sdd_stop.handle_stop(payload)
    except Exception:  # noqa: BLE001 - an SDD failure must not hide the goal decision
        sdd_result = {}
    if sdd_result.get("followup_message"):
        return sdd_result
    if payload.get("status") != "completed":
        return {}
    if os.environ.get("IGX_GOAL_MODE", "").strip().lower() in ("off", "shadow"):
        return {}
    try:
        import igx_reconcile  # noqa: PLC0415

        refusal = igx_reconcile.live_stop(payload)
    except Exception:  # noqa: BLE001 - fail open
        return {}
    return {"followup_message": str(refusal.get("reason") or "")} if refusal else {}


def main() -> int:
    if os.environ.get("IGX_HOOKS", "").strip().lower() == "off":
        sys.stdout.write("{}")
        return 0
    result: dict = {}
    try:
        payload = json.loads(sys.stdin.buffer.read().decode("utf-8-sig") or "{}")
        if isinstance(payload, dict) and payload.get("hook_event_name") in (None, "stop"):
            result = decide(payload)
    except Exception:  # noqa: BLE001 - fail open
        result = {}
    sys.stdout.write(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
