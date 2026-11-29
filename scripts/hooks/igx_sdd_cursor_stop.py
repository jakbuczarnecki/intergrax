# © Artur Czarnecki. All rights reserved.
"""Cursor stop adapter for enrolled IGX-SDD sessions only (opt-in)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _client_identity(payload: dict) -> str | None:
    for key in ("conversation_id", "generation_id", "session_id"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _find_root(payload: dict) -> Path | None:
    roots = payload.get("workspace_roots") or []
    for raw in roots:
        path = Path(str(raw).replace("file:///", "").replace("file://", ""))
        if (path / ".git").exists():
            return path
    return None


def _continuation_fingerprint(state: object, ready: list[str]) -> str:
    import hashlib

    payload = {
        "ready": ready,
        "residual": getattr(state, "residual", None),
        "revision": getattr(state, "revision", 0),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        print(json.dumps({}))
        return 0
    status = str(payload.get("status", "completed"))
    if status in {"error", "aborted"}:
        print(json.dumps({}))
        return 0
    client_id = _client_identity(payload)
    if not client_id:
        print(json.dumps({}))
        return 0
    root = _find_root(payload)
    if root is None:
        print(json.dumps({}))
        return 0
    from scripts.governance.igx_gov import sdd

    match = None
    for ledger_file, enr, state in sdd._iter_enrollments(root):
        if enr.get("client_id") != client_id:
            continue
        enr_session = (enr.get("session_name") or "").strip()
        if enr_session and enr_session != state.session_name:
            continue
        match = (ledger_file, enr, state)
        break
    if match is None:
        print(json.dumps({}))
        return 0
    ledger_file, enr, state = match
    handoff = sdd.HandoffFields(
        delivery_method="IGX-SDD v0.2",
        session_name=state.session_name,
        ticket=state.ticket,
        delta_ref=state.delta_ref,
    )
    ready = sdd._recompute_ready(state)
    if ready:
        code, out = sdd.EXIT_FINISH_CONTINUE, {"action": "CONTINUE", "next_task": ready[0], "ready": ready}
    else:
        code, out = sdd.cmd_finish(root, handoff)
    if code != sdd.EXIT_FINISH_CONTINUE:
        print(json.dumps({}))
        return 0
    budget = int(enr.get("continuation_budget", 0))
    if budget <= 0:
        print(json.dumps({}))
        return 0
    fp = _continuation_fingerprint(state, ready or list(out.get("ready") or []))
    if enr.get("last_continuation_fp") == fp:
        print(json.dumps({}))
        return 0
    nxt = out.get("next_task", "next authorized task")
    new_budget = budget - 1
    code, _ = sdd.update_enrollment_continuation(
        root,
        handoff,
        continuation_budget=new_budget,
        last_continuation_fp=fp,
    )
    if code != sdd.EXIT_OK:
        print(json.dumps({}))
        return 0
    print(json.dumps({"followup_message": f"IGX-SDD CONTINUE: execute {nxt} per enrolled contract."}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
