# © Artur Czarnecki. All rights reserved.
"""Cursor stop adapter for enrolled IGX-SDD sessions only (opt-in)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _find_root(payload: dict) -> Path | None:
    roots = payload.get("workspace_roots") or []
    for raw in roots:
        path = Path(raw.replace("file:///", "").replace("file://", ""))
        if (path / ".git").exists():
            return path
    cwd = Path.cwd()
    if (cwd / ".git").exists():
        return cwd
    if (_REPO / ".git").exists():
        return _REPO
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        print(json.dumps({}))
        return 0
    status = payload.get("status", "completed")
    if status in {"error", "aborted"}:
        print(json.dumps({}))
        return 0
    root = _find_root(payload)
    if root is None:
        print(json.dumps({}))
        return 0
    active = root / ".tmp" / "session" / "sdd" / "active.json"
    if not active.is_file():
        print(json.dumps({}))
        return 0
    data = json.loads(active.read_text(encoding="utf-8"))
    session = data.get("session_name", "")
    if not session:
        print(json.dumps({}))
        return 0
    from scripts.governance.igx_gov import sdd

    ledger_data = json.loads((root / data["ledger"]).read_text(encoding="utf-8"))
    if ledger_data.get("session_name") and ledger_data.get("session_name") != session:
        print(json.dumps({}))
        return 0
    handoff = sdd.HandoffFields(
        delivery_method="IGX-SDD v0.2",
        session_name=session,
        ticket=ledger_data.get("ticket", ""),
        delta_ref=ledger_data.get("delta_ref", ""),
    )
    ledger_file = root / data["ledger"]
    if not ledger_file.is_file():
        print(json.dumps({}))
        return 0
    state = sdd._load_ledger(ledger_file)
    if state is None:
        print(json.dumps({}))
        return 0
    if state.session_name and state.session_name != session:
        print(json.dumps({}))
        return 0
    ready = sdd._recompute_ready(state)
    if ready:
        code, out = sdd.EXIT_FINISH_CONTINUE, {"action": "CONTINUE", "next_task": ready[0], "ready": ready}
    else:
        code, out = sdd.cmd_finish(root, handoff)
    if code == sdd.EXIT_FINISH_CONTINUE:
        nxt = out.get("next_task", "next authorized task")
        print(json.dumps({"followup_message": f"IGX-SDD CONTINUE: execute {nxt} per enrolled contract."}))
        return 0
    print(json.dumps({}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
