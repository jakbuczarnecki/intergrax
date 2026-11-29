# © Artur Czarnecki. All rights reserved.
"""Narrow Cursor prompt/stop adapter; observed identity is not edit authority."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _identity(payload: dict) -> tuple[str, str] | None:
    client, generation = payload.get("conversation_id"), payload.get("generation_id")
    if all(isinstance(v, str) and v.strip() for v in (client, generation)):
        return client, generation
    return None


def _find_root(payload: dict) -> Path | None:
    roots = payload.get("workspace_roots")
    if not isinstance(roots, list):
        return None
    matches: set[Path] = set()
    for raw in roots:
        if not isinstance(raw, str):
            continue
        if raw.startswith("file://"):
            url = urlsplit(raw)
            if url.netloc not in ("", "localhost"):
                continue
            raw = unquote(url.path)
            if sys.platform == "win32" and len(raw) >= 3 and raw[0] == "/" and raw[2] == ":":
                raw = raw[1:]
        path = Path(raw)
        if path.is_absolute() and (path / ".git").exists():
            matches.add(path.resolve())
    return next(iter(matches)) if len(matches) == 1 else None


def handle_prompt(payload: dict) -> dict:
    from scripts.governance.igx_gov import sdd

    identity, root = _identity(payload), _find_root(payload)
    if not identity or root is None:
        return {"continue": True}
    client, generation = identity
    prompt = payload.get("prompt")
    handoff = None
    if isinstance(prompt, str):
        try:
            parsed = sdd.parse_field_block(prompt)
            if parsed.delivery_method == "IGX-SDD v0.2":
                handoff = parsed
        except ValueError:
            pass
    key = sdd._ledger_key(root, handoff) if handoff else None
    sdd.invalidate_cursor_bindings(root, client_id=client, except_key=key)
    if handoff:
        sdd.observe_cursor_handoff(root, handoff, client_id=client, generation_id=generation)
    return {"continue": True}


def handle_stop(payload: dict) -> dict:
    from scripts.governance.igx_gov import sdd

    identity, root = _identity(payload), _find_root(payload)
    if not identity or root is None:
        return {}
    client, generation = identity
    if payload.get("status") != "completed":
        sdd.invalidate_cursor_bindings(root, client_id=client)
        return {}
    count = payload.get("loop_count")
    if type(count) is not int or count < 0 or count >= 5:
        return {}
    matches = [
        state for _, _, state in sdd._iter_enrollments(root)
        if not state.simulated and state.client_id == client and state.generation_id == generation
    ]
    if len(matches) != 1:
        return {}
    state = matches[0]
    handoff = sdd.HandoffFields("IGX-SDD v0.2", state.session_name, state.ticket, state.delta_ref)
    code, out = sdd.update_enrollment_continuation(
        root, handoff, client_id=client, generation_id=generation
    )
    if code != sdd.EXIT_OK:
        return {}
    return {"followup_message": f"IGX-SDD CONTINUE: execute {out['next_task']} per enrolled contract."}


def main() -> int:
    prompt_mode = "--prompt" in sys.argv[1:]
    default = {"continue": True} if prompt_mode else {}
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            result = default
        elif prompt_mode and payload.get("hook_event_name") == "beforeSubmitPrompt":
            result = handle_prompt(payload)
        elif not prompt_mode and payload.get("hook_event_name") == "stop":
            result = handle_stop(payload)
        else:
            result = default
    except (OSError, ValueError, TypeError, KeyError):
        result = default
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
