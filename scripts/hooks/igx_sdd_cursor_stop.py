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


def _normalize_workspace_root(raw: str) -> str | None:
    text = raw.strip()
    if not text:
        return None
    if text.startswith("file://"):
        url = urlsplit(text)
        if url.netloc not in ("", "localhost"):
            return None
        text = unquote(url.path)
    if sys.platform == "win32" and len(text) >= 3 and text[0] == "/" and text[2] == ":":
        text = text[1:]
    return text


def _find_host_workspace(payload: dict) -> Path | None:
    roots = payload.get("workspace_roots")
    if not isinstance(roots, list):
        return None
    matches: set[Path] = set()
    for item in roots:
        if not isinstance(item, str):
            continue
        normalized = _normalize_workspace_root(item)
        if normalized is None:
            continue
        path = Path(normalized)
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
    enrollment_recovery = isinstance(prompt, str) and sdd.handoff_requests_enrollment_recovery(prompt)
    ownership_transfer = isinstance(prompt, str) and sdd.handoff_requests_ownership_transfer(prompt)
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
        enrollment_recovery=enrollment_recovery,
        ownership_transfer=ownership_transfer,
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


def _trace_hook(
    payload: dict[str, object] | None,
    result: dict[str, object],
    *,
    stage: str,
    detail: str | None = None,
) -> None:
    try:
        path = _REPO / ".tmp" / "session" / "sdd" / "cursor-hook-trace.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        record: dict[str, object] = {
            "event": (payload or {}).get("hook_event_name"),
            "conversation_id": (payload or {}).get("conversation_id"),
            "generation_id": (payload or {}).get("generation_id"),
            "result_keys": sorted(result.keys()),
            "stage": stage,
        }
        if detail:
            record["detail"] = detail
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError:
        pass


def _read_stdin_json() -> object:
    raw = sys.stdin.buffer.read()
    if not raw:
        return None
    return json.loads(raw.decode("utf-8-sig"))


def main() -> int:
    prompt_mode = "--prompt" in sys.argv[1:]
    default: dict[str, object] = {"continue": True} if prompt_mode else {}
    payload: dict[str, object] | None = None
    result = default
    stage = "parsed"
    detail: str | None = None
    try:
        loaded = _read_stdin_json()
        payload = loaded if isinstance(loaded, dict) else None
        if not isinstance(loaded, dict):
            detail = "stdin_not_object"
            result = default
        elif prompt_mode and loaded.get("hook_event_name") == "beforeSubmitPrompt":
            _trace_hook(payload, default, stage="pre_route")
            result = handle_prompt(loaded)
            stage = "post_route"
        elif not prompt_mode and loaded.get("hook_event_name") == "stop":
            _trace_hook(payload, default, stage="pre_route")
            result = handle_stop(loaded)
            stage = "post_route"
        else:
            detail = "event_unhandled"
            result = default
    except json.JSONDecodeError:
        detail = "stdin_json_decode"
        result = default
        stage = "stdin"
    except (OSError, ValueError, TypeError, KeyError) as exc:
        detail = type(exc).__name__
        result = default
    _trace_hook(payload, result, stage=stage, detail=detail)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
