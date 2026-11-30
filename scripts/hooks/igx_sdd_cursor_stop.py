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


def _find_host_workspace(payload: dict) -> Path | None:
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

    identity, host = _identity(payload), _find_host_workspace(payload)
    if not identity or host is None:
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
    if handoff is None:
        sdd.invalidate_cursor_bindings(host, client_id=client)
        for repo in sdd.discover_nested_execution_repositories(host):
            if repo != host:
                sdd.invalidate_cursor_bindings(repo, client_id=client)
        return {"continue": True}
    execution = sdd.resolve_execution_repository(host, handoff)
    if execution is None:
        return {"continue": True}
    key = sdd._ledger_key(execution, handoff)
    sdd.invalidate_cursor_bindings(execution, client_id=client, except_key=key)
    sdd.observe_cursor_handoff(
        execution,
        handoff,
        client_id=client,
        generation_id=generation,
        host_workspace_root=host,
    )
    return {"continue": True}


def handle_stop(payload: dict) -> dict:
    from scripts.governance.igx_gov import sdd

    identity, host = _identity(payload), _find_host_workspace(payload)
    if not identity or host is None:
        return {}
    client, generation = identity
    if payload.get("status") != "completed":
        sdd.invalidate_cursor_bindings(host, client_id=client)
        for repo in sdd.discover_nested_execution_repositories(host):
            if repo != host:
                sdd.invalidate_cursor_bindings(repo, client_id=client)
        return {}
    count = payload.get("loop_count")
    if type(count) is not int or count < 0 or count >= 5:
        return {}
    route = sdd.match_host_ledger_enrollments(host, client_id=client, generation_id=generation)
    if len(route) != 1:
        return {}
    execution, state = route[0]
    handoff = sdd._handoff_from_ledger_state(state)
    code, out = sdd.update_enrollment_continuation(execution, handoff, client_id=client, generation_id=generation)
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
