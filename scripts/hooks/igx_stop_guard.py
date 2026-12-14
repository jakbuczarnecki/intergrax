# © Artur Czarnecki. All rights reserved.
"""Plan-driven Stop hook: keep an agent working while its active plan has open steps (stdlib only).

The active plan is named in the one-line file ``.tmp/session/autonomy/active-plan`` (a path to a
markdown plan with ``- [ ]`` / ``- [x]`` step lists). Without that file the hook allows every stop.

Hook mode (no arguments, Claude Code ``Stop`` event or Cursor native ``stop``, JSON on stdin):

* allow when ``status`` is ``error`` or ``aborted`` (a failed or cancelled run is never continued);
* allow when no visible assistant text exists (payload or transcript tail), because an escalation
  cannot be told apart from an ordinary stop;
* owner binding (T-IGX-177-A, T-IGX-012-A task-bounded autonomy): only ``start --session <id>`` (default: env
  ``CLAUDE_CODE_SESSION_ID``) or ``ExitPlanMode`` autostart binds the owner; a Stop event NEVER binds it. A plan
  without an owner is nobody's: it blocks no Claude Code session (events with a ``session_id``), and events of another
  ``session_id`` are allowed silently. T-IGX-178-A: while the active plan has an unblocked open step (F10: or, when
  owned, any ``- [!]`` step), ``start`` of another plan and ``stop`` are refused unless ``--session`` names the
  recorded owner or ``--takeover`` is given; restarting the same plan keeps the owner;
* a step ``- [!] <step> - <reason>`` is blocked: not open for continuation and not done;
* ``WAITING:`` and ``ESCALATION: <type>`` pass only when no unblocked open step remains (the plan stays active);
  with one they are blocked and counted. Mark a waiting or escalated step ``- [!] <step> - <reason>``;
* an ``ESCALATION:`` without one of the three Operator types (scope-cost, missing-access, contradiction) is blocked
  and counted like any other non-final stop;
* one anti-loop budget (``MAX_BLOCKS``): every non-final stop (plain, WAITING, ESCALATION, refused PLAN COMPLETE)
  counts while the signature (plan path plus ordered mark vector) is unchanged; the last one is blocked with the
  request to end the turn with ``PLAN STALLED: <open steps>`` (reported as stalled, never as completion), and the
  next stop passes;
* ``PLAN COMPLETE`` clears the active plan only when every step is done; with an unblocked open step it is blocked
  with the open step named, and with a blocked ``- [!]`` step it is refused (the plan stays active: report
  ``ESCALATION: <type>`` or ``WAITING: <operator action>`` or finish the blocked step);
* allow when no unblocked open step is left (the plan is cleared when every step is done, kept when some is blocked);
* otherwise continue with the next open step.

Claude-shaped input (non-empty ``last_assistant_message``) continues with ``decision: block`` and
``reason`` only. Cursor-native input (no such message) is decided by ``igx_cursor_stop.py`` (plan
ownership, end markers, stall states) and continues with ``followup_message`` only; it also reads
Cursor plan files with frontmatter ``todos:``. In goal mode (``IGX_GOAL_MODE=on``) Cursor-native input is judged
by ``igx_reconcile.live_stop`` like Claude-shaped input and continues with ``followup_message``. This generic guard is
not registered in Cursor: ``.cursor/hooks.json`` registers ``scripts/hooks/igx_cursor_stop_dispatch.cmd``, which
runs the SDD continuation first and ``live_stop`` second.
A numeric ``loop_limit`` that drops further follow-ups leaves the plan active; that is not
``PLAN COMPLETE``.

Loop limit: the third consecutive non-final stop without any checkbox change is blocked with the ``PLAN STALLED``
request and the following stop passes (the counter resets), so the hook can never spin forever. A second delivery of
the same ``conversation_id`` and ``generation_id`` does not advance the counter. Any error allows the stop.
``IGX_HOOKS=off`` disables it.

Root (T-IGX-178-A): ``find_root`` walks from the cwd up to the nearest directory with ``.git`` (a worktree's
``.git`` file counts) and never beyond, so each worktree has its own active plan and a worktree nested under another
checkout never sees that checkout's plan; ``CLAUDE_PROJECT_DIR`` is used only when the cwd is in no checkout.

Autostart (``PostToolUse`` hook, argument ``autostart``): only ``ExitPlanMode`` starts a plan (the user accepted it
in Plan Mode = explicit go-ahead): a multi-step checkbox plan (at least two steps, one open) becomes the active plan
bound to the event ``session_id`` when no held plan exists in that checkout and the plan was not stopped by the
Operator. Writing never starts a plan: for ``Write``/``Edit``/``MultiEdit`` of ``agent-env/plans/<name>.md`` the model
only gets a one-line ``prepared, NOT started`` context; there is no pending
state and no blocked stop for an unstarted plan. Cursor: the generic guard is not registered there, so no autostart.

Operator stop (T-IGX-012-A): ``stop``/``cancel`` clears the plan; if steps were open it is recorded in
``.tmp/session/autonomy/stopped-plans.json`` (stopped is not ``PLAN COMPLETE``); ``start`` of it needs ``--resume``.

CLI mode (used by the ``/igx-run-plan`` skill)::

    python scripts/hooks/igx_stop_guard.py start <plan.md> [--session <id>] [--takeover] [--resume] [--unbound]
    python scripts/hooks/igx_stop_guard.py stop|cancel [--session <id>] [--takeover]
    python scripts/hooks/igx_stop_guard.py status            # print the next open step
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ACTIVE = Path(".tmp") / "session" / "autonomy" / "active-plan"
STATE = Path(".tmp") / "session" / "autonomy" / "stop-state.json"
KEYS = Path(".tmp") / "session" / "autonomy" / "stop-last-keys.json"
LEGACY_PENDING = Path(".tmp") / "session" / "autonomy" / "pending-plan.json"
STOPPED = Path(".tmp") / "session" / "autonomy" / "stopped-plans.json"
MAX_BLOCKS = 3
_TAIL_BYTES = 65536
_STEP = re.compile(r"^\s*[-*]\s+\[( |x|X|!)\]\s+(.*\S)\s*$")


def find_root(start: Path | None = None) -> Path | None:
    """Directory that holds ``.tmp/session/autonomy/active-plan`` : project dir
    variable, else the cwd and its parents up to the nearest checkout root (``.git``), never beyond it (T-IGX-178-A
    worktree isolation)."""
    here = (start or Path.cwd()).resolve()
    for base in [here, *here.parents]:
        if (base / ACTIVE).is_file():
            return base
        if (base / ".git").exists():
            return None  # the nearest checkout (worktree) wins over the project dir variable
    env = os.environ.get("CLAUDE_PROJECT_DIR")
    if env and (Path(env) / ACTIVE).is_file():
        return Path(env)
    return None


def project_root() -> Path:
    """Where a new active-plan file goes: the nearest parent with ``.git`` (the worktree), else the project dir
    variable, else the cwd."""
    here = Path.cwd().resolve()
    found = next((p for p in [here, *here.parents] if (p / ".git").exists()), None)
    env = os.environ.get("CLAUDE_PROJECT_DIR")
    return found or (Path(env) if env else here)


def read_plan(root: Path) -> tuple[Path, list[tuple[bool, str]]] | None:
    raw = (root / ACTIVE).read_text(encoding="utf-8").strip().splitlines()
    if not raw or not raw[0].strip():
        return None
    plan = Path(raw[0].strip())
    plan = plan if plan.is_absolute() else root / plan
    steps = _steps_of(plan)
    return plan, steps


_SPEC_LINE = re.compile(r"^\s*Specification:\s*`?([^`\s]+)`?\s*$")


def plan_specification(plan: Path) -> str:
    """The ``Specification: <path>`` line of a derived plan (core, Delivery specifications), else ``""``."""
    try:
        head = plan.read_text(encoding="utf-8").splitlines()[:5]
    except OSError:
        return ""
    return next((m.group(1) for m in map(_SPEC_LINE.match, head) if m), "")


def _load_state(root: Path) -> dict:
    try:
        data = json.loads((root / STATE).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_state(root: Path, state: dict) -> None:
    try:
        (root / STATE).parent.mkdir(parents=True, exist_ok=True)
        (root / STATE).write_text(json.dumps(state), encoding="utf-8")
    except OSError:
        pass


def _clear(root: Path) -> None:
    for rel in (ACTIVE, STATE):
        try:
            (root / rel).unlink()
        except OSError:
            pass


_ESCALATION_TYPE_RE = re.compile(
    r"\s*<?(?:scope(?:[-_ ]?cost)?|cost|contradiction|missing[-_ ]?access|access)\b",
    re.IGNORECASE,
)


def _escalation_type_ok(text: str) -> bool:
    """``ESCALATION:`` must name one of the three Operator types (scope-cost, missing-access, contradiction);
    anything else is a procedural question the agent decides itself."""
    return bool(_ESCALATION_TYPE_RE.match(text[len("ESCALATION:") :]))


def _emit(payload: dict) -> int:
    sys.stdout.write(json.dumps(payload))
    return 0


def _note_keys(data: dict) -> None:
    """Record stdin key names only, under ``.tmp``, so a live stop can be checked without polling."""
    try:
        root = project_root()
        path = root / KEYS
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "keys": sorted(str(key) for key in data),
            "status": data.get("status") if isinstance(data.get("status"), str) else None,
            "loop_count": data.get("loop_count") if isinstance(data.get("loop_count"), int) else None,
            "hook_event_name": data.get("hook_event_name") if isinstance(data.get("hook_event_name"), str) else None,
            "has_transcript": bool(data.get("transcript_path")),
            "has_message": bool(str(data.get("last_assistant_message") or "").strip()),
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
    except (OSError, TypeError):
        pass


def _content_text(content: object) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") if isinstance(item.get("text"), str) else item.get("content")
                if isinstance(text, str):
                    parts.append(text)
                elif text is not None:
                    parts.append(_content_text(text))
        return "\n".join(part for part in parts if part).strip()
    if isinstance(content, dict):
        nested = content.get("text") if isinstance(content.get("text"), str) else content.get("content")
        return _content_text(nested)
    return ""


def _assistant_text(obj: object) -> str:
    if not isinstance(obj, dict):
        return ""
    message = obj.get("message")
    role = str(obj.get("role") or obj.get("type") or "")
    if role.lower() == "assistant":
        content = obj.get("content")
        if content is None and isinstance(message, dict):
            content = message.get("content")
        if content is None:
            content = obj.get("text")
        return _content_text(content)
    if isinstance(message, dict) and str(message.get("role") or "").lower() == "assistant":
        return _content_text(message.get("content"))
    return ""


def _tail_assistant(path: Path) -> str:
    try:
        raw = path.read_bytes()
    except OSError:
        return ""
    chunk = raw[-_TAIL_BYTES:]
    text = ""
    for line in chunk.decode("utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            found = _assistant_text(json.loads(line))
        except ValueError:
            continue
        if found:
            text = found
    return text


def _visible_message(data: dict) -> str:
    raw = data.get("last_assistant_message")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    transcript = data.get("transcript_path")
    if isinstance(transcript, str) and transcript.strip():
        return _tail_assistant(Path(transcript))
    return ""


def _native_cursor(data: dict) -> bool:
    raw = data.get("last_assistant_message")
    if isinstance(raw, str) and raw.strip():
        return False
    return "loop_count" in data or data.get("hook_event_name") == "stop"


def _event_key(data: dict, signature: str) -> str:
    loop = data.get("loop_count")
    return "|".join(
        (
            str(data.get("conversation_id") or ""),
            str(data.get("generation_id") or ""),
            str(loop if loop is not None else ""),
            signature,
        )
    )


def _cursor_module():
    """Import the Cursor adapter; the script may run through ``runpy.run_path`` without its dir on sys.path."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import igx_cursor_stop

    return igx_cursor_stop


def _signature(plan: Path, steps: list[tuple[bool, str]]) -> str:
    """Plan path plus the ordered mark vector (``' '``/``x``/``!``), so one resolved and one new blocker differ."""
    marks = _marks_of(plan) if plan.is_file() else []
    vector = "".join(m for m, _ in marks) if marks else "".join("x" if done else " " for done, _ in steps)
    return f"{plan}|{vector}"


def _stall_reason(open_steps: list[str]) -> str:
    return (
        f"igx stop guard: {MAX_BLOCKS} non-final stops without a checkbox change on '{open_steps[0][:80]}'. "
        "This is the anti-loop release, not completion: end this turn with the line "
        f"`PLAN STALLED: <open steps>` (open steps: {'; '.join(s[:60] for s in open_steps[:5])}). "
        "The plan stays active (`/igx-run-plan stop` ends it)."
    )


def decide(root: Path, data: dict) -> dict | None:
    """Hook decision as a JSON-able dict, or None to allow silently."""
    if not isinstance(data, dict):
        return None
    if not (root / ACTIVE).is_file():
        return None
    loaded = read_plan(root)
    if loaded is None:
        return None
    if _native_cursor(data):
        plan, steps = loaded
        result, clear = _cursor_module().decide_cursor(root, data, plan, steps, root / ACTIVE, MAX_BLOCKS)
        if clear:
            _clear(root)
        return result
    status = str(data.get("status") or "")
    if status.strip().lower() in ("error", "aborted"):
        return None
    state = _load_state(root)
    owner = str(state.get("owner") or "")
    sid = str(data.get("session_id") or "")
    if sid and not owner:
        return None  # an unbound plan is nobody's: a Stop event never binds the owner (T-IGX-012-A)
    if sid and sid != owner:
        return None  # another session's stop is not this plan's
    keep = {"owner": owner} if owner else {}
    text = _visible_message(data)
    if not text:
        return None
    plan, steps = loaded
    open_steps = _open_unblocked(plan, steps)
    signature = _signature(plan, steps)
    prior = int(state.get("blocks", 0)) if state.get("signature") == signature else 0  # one budget, any non-final stop
    if text.startswith("PLAN COMPLETE") and not open_steps:
        blocked = [step for done, step in steps if not done]
        if not blocked:
            _clear(root)
            return None
        # A `- [!]` step is unfinished work: PLAN COMPLETE is refused and the plan stays active.
        pc_sig = f"{signature}|plan-complete"
        pc_blocks = int(state.get("blocks", 0)) + 1 if state.get("signature") == pc_sig else 1
        if pc_blocks >= MAX_BLOCKS:
            _save_state(root, keep)
            return {
                "systemMessage": (
                    f"igx stop guard: {MAX_BLOCKS} refused PLAN COMPLETE with blocked step '{blocked[0][:80]}'; "
                    "allowing this stop once. The plan is still active (`/igx-run-plan stop` ends it)."
                )
            }
        reason = (
            f"PLAN COMPLETE refused: blocked plan step `- [!]` remains: {blocked[0][:160]}. Report "
            "ESCALATION: <type> or WAITING: <operator action> for it, or finish the blocked step; "
            "the plan stays active."
        )
        _save_state(root, {**keep, "signature": pc_sig, "blocks": pc_blocks})
        return {"decision": "block", "reason": reason}
    unfinished = [step for done, step in steps if not done]
    bad_type = text.startswith("ESCALATION:") and not _escalation_type_ok(text)
    if not open_steps:
        if not unfinished:
            _clear(root)
            return None
        if not bad_type:
            return None  # nothing unblocked is left: WAITING, a typed ESCALATION or any stop passes
    pending = open_steps or unfinished
    if state.get("stalled") == signature:
        _save_state(root, keep)  # the anti-loop release: the stall was reported, the counter restarts
        return None
    first = pending[0][:160]
    if text.startswith("WAITING:"):
        reason = (
            f"WAITING refused: unblocked open step: {first}. Continue it or another independent open step; mark a "
            "step that waits on an executor, reviewer, CI, external operation or Operator decision "
            "`- [!] <step> - waiting: <who>`. WAITING passes when no unblocked open step remains."
        )
    elif bad_type:
        reason = (
            "Not an Operator escalation type. Decide procedural choices (review recording, tests, retry, next task, "
            "reversible steps) from the rules and continue; Operator-reserved merges are reported with "
            "`WAITING: operator merge PR #<n>`. Types: scope-cost, missing-access, contradiction."
        )
    elif text.startswith("ESCALATION:"):
        reason = (
            f"Open independent plan step: {first}. Mark the escalated step `- [!] <step> - <reason>` and continue "
            "with the next independent step; ESCALATION passes when no unblocked open step remains."
        )
    elif text.startswith("PLAN COMPLETE"):
        reason = (
            f"PLAN COMPLETE refused: open plan step: {first}. Finish it, or mark it "
            "`- [!] <step> - <reason>` when blocked, and continue."
        )
    else:
        reason = (
            f"Open plan step: {first}. Continue; a step waiting on an executor, reviewer, CI or the "
            "Operator is `- [!] <step> - waiting: <who>`; stop only with ESCALATION: <type>, WAITING: (no unblocked "
            "step left) or PLAN COMPLETE."
        )
    event = _event_key(data, signature)
    tracked = bool(data.get("conversation_id") or data.get("generation_id"))
    if tracked and state.get("last_event") == event and isinstance(state.get("last_result"), dict):
        return state["last_result"]
    blocks = prior + 1
    stalled = blocks >= MAX_BLOCKS
    if stalled:
        reason = _stall_reason(pending)
    result = {"decision": "block", "reason": reason}
    _save_state(
        root,
        {
            **keep,
            "signature": signature,
            "blocks": blocks,
            "last_event": event,
            "last_result": result,
            **({"stalled": signature} if stalled else {}),
        },
    )
    return result


def _root_path(value: str) -> Path:
    """Workspace root string to a path; URI-style Windows roots (``/d:/x``, ``file:///d:/x``) become ``D:/x``."""
    text = value.strip()
    if text.lower().startswith("file://"):
        text = unquote(text[7:])
    drive = re.match(r"^/([A-Za-z]):[/\\]", text)
    if drive:
        text = drive.group(1).upper() + text[2:]
    return Path(text)


def _discover_root(data: dict) -> Path | None:
    start = str(data.get("cwd") or "")
    if start:
        return find_root(Path(start))
    roots = data.get("workspace_roots")
    for value in roots if isinstance(roots, list) else []:
        if isinstance(value, str) and value.strip():
            found = find_root(_root_path(value))
            if found is not None:
                return found
    return find_root(None)


_MERGE_REQUEST = re.compile(
    r"waiting:\s*operator merge|operator merge|manual(ly)? merge|merge (it |the pr )?manually|please merge"
    r"|r\u0119czn\w+ merge|merge r\u0119czn\w+|merge (przez )?operatora|zmerguj",
    re.IGNORECASE,
)
_PR_NUMBER = re.compile(r"(?:\bPR\s*#?|#|/pull/)(\d{2,7})\b")


def unready_merge_request(data: dict) -> str | None:
    """Reason to continue when the final message asks for an Operator merge of a PR the guard never found ready.

    Asked once (``stop_hook_active`` ends it), so a plain mention of a merge cannot trap a session.
    """
    if data.get("stop_hook_active"):
        return None
    asked = {
        number
        for line in _visible_message(data).splitlines()
        if _MERGE_REQUEST.search(line)
        for number in _PR_NUMBER.findall(line)
    }
    if not asked:
        return None
    path = data.get("transcript_path")
    seen = Path(path).read_text(encoding="utf-8", errors="replace") if isinstance(path, str) and path else ""
    unready = sorted(n for n in asked if f"OPERATOR MERGE READY: PR #{n} @ " not in seen)
    if not unready:
        return None
    return (
        f"PR #{', #'.join(unready)}: no 'OPERATOR MERGE READY' from the merge guard in this session, so do not ask "
        "the Operator to merge. Check CI, fix red checks yourself, get the review, then run igx_gov merge (or "
        "publish-run if you implemented it) and ask only if it prints that line. If you were not asking for a "
        "merge, end your turn."
    )


def _shadow_capture(data: dict) -> str | None:
    """Active plan before the old guard decides (``PLAN COMPLETE`` clears the pointer); never raises."""
    if os.environ.get("IGX_GOAL_MODE", "").strip().lower() != "shadow":
        return None
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import igx_reconcile

        return igx_reconcile.capture_plan(data)
    except BaseException:  # noqa: BLE001 - the new code must never change the old decision
        return None


def _shadow(data: dict, result: dict | None, plan: str | None = None) -> None:
    """Shadow comparison with the goal reconcile (only with ``IGX_GOAL_MODE=shadow``; no effect on this guard)."""
    if os.environ.get("IGX_GOAL_MODE", "").strip().lower() != "shadow":
        return
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import igx_reconcile

        blocked = bool(result) and ("decision" in result or "followup_message" in result)
        igx_reconcile.shadow_stop(data, "block" if blocked else "allow", plan)
    except BaseException:  # noqa: BLE001, S110 - the new code must never change the old decision
        pass


def _goal_mode() -> str:
    value = os.environ.get("IGX_GOAL_MODE", "").strip().lower()
    return value if value in ("off", "shadow") else "on"


def _live_stop(data: dict) -> dict | None:
    """Stop decision of ``igx_reconcile`` (mode ``on``); a failure of the new code never traps a session."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import igx_reconcile

    return igx_reconcile.live_stop(data)


def hook() -> int:
    if os.environ.get("IGX_HOOKS", "").strip().lower() == "off":
        return 0
    try:
        data = json.loads(sys.stdin.read() or "{}")
        if not isinstance(data, dict):
            return 0
        _note_keys(data)
        if reason := unready_merge_request(data):
            return _emit(
                {"followup_message": reason} if _native_cursor(data) else {"decision": "block", "reason": reason}
            )
        if _goal_mode() == "on":
            # the decision comes from igx_reconcile; its root is the checkout, not the active-plan pointer
            result = _live_stop(data)
            if result and _native_cursor(data):  # Cursor continues with a follow-up message, not a block decision
                result = {"followup_message": str(result.get("reason") or "")}
            return _emit(result) if result else 0
        root = _discover_root(data)
        if root is None:
            return 0
        captured = _shadow_capture(data)
        result = decide(root, data)
        _shadow(data, result, captured)
        return _emit(result) if result else 0
    except Exception:  # noqa: BLE001 - fail open: a broken guard must never trap a session
        return 0


def _live_plan(root: Path) -> Path | None:
    """The active plan when it still has an unblocked open step (another session may be working on it)."""
    try:
        loaded = read_plan(root) if (root / ACTIVE).is_file() else None
        if loaded is None or not loaded[0].is_file():
            return None
        return loaded[0] if _open_unblocked(loaded[0], loaded[1]) else None
    except (OSError, ValueError):
        return None


def _held_plan(root: Path) -> Path | None:
    """The active plan no other session may take (F10): the live plan, or an owned plan with any unfinished step
    (``- [ ]`` or ``- [!]``), so an owner waiting on a blocker keeps it. An unbound waiting plan stays nobody's."""
    live = _live_plan(root)
    if live is not None:
        return live
    try:
        loaded = read_plan(root) if (root / ACTIVE).is_file() else None
        if loaded is None or not loaded[0].is_file() or not _load_state(root).get("owner"):
            return None
        return loaded[0] if any(not done for done, _ in loaded[1]) else None
    except (OSError, ValueError):
        return None


def _conflict(root: Path, plan: Path | None, session: str, takeover: bool) -> str:
    """Why ``start``/``stop`` may not replace or clear the live plan of another session (empty when allowed)."""
    live = _held_plan(root)
    if live is None or takeover:
        return ""
    owner = str(_load_state(root).get("owner") or "")
    same = plan is not None and live.resolve() == plan.resolve()
    if not owner and (plan is None or same):
        return ""  # nobody bound yet: clearing or restarting the same plan
    if owner and (session == owner or (same and not session)):
        return ""  # the owner itself, or a restart of the same plan that keeps the owner
    who = f"session {owner}" if owner else "an unbound session"
    return (
        f"active plan {live} (owned by {who}) still has open steps; not replaced or cleared. Pass --session <owner> "
        "when this session owns it, or --takeover only on an explicit Operator decision.\n"
    )


def _start(root: Path, plan: Path, session: str) -> None:
    """Write the active-plan file; keeps the recorded owner when the same plan is restarted without a session."""
    target = root / ACTIVE
    try:
        current = target.read_text(encoding="utf-8").strip().splitlines()[0].strip() if target.is_file() else ""
    except (OSError, IndexError):
        current = ""
    same = bool(current) and Path(current).resolve() == plan.resolve()
    owner = session or (str(_load_state(root).get("owner") or "") if same else "")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(str(plan) + "\n", encoding="utf-8")
    _save_state(root, {"owner": owner} if owner else {})
    try:
        (root / LEGACY_PENDING).unlink()  # cleanup of a retired pending entry
    except OSError:
        pass


def _stopped(root: Path) -> dict:
    try:
        data = json.loads((root / STOPPED).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_stopped(root: Path, data: dict) -> None:
    try:
        (root / STOPPED).parent.mkdir(parents=True, exist_ok=True)
        (root / STOPPED).write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass


def _is_stopped(root: Path, plan: Path) -> bool:
    return str(plan.resolve()) in _stopped(root)


def _cli_flags(args: list[str]) -> tuple[list[str], str, bool, bool, bool]:
    rest, session, takeover, resume, unbound, i = [], "", False, False, False, 0
    while i < len(args):
        if args[i] == "--takeover":
            takeover = True
        elif args[i] == "--resume":
            resume = True
        elif args[i] == "--unbound":
            unbound = True
        elif args[i] == "--session" and i + 1 < len(args):
            session = args[i + 1]
            i += 1
        else:
            rest.append(args[i])
        i += 1
    return rest, session, takeover, resume, unbound


def _owned_restart(root: Path, plan: Path) -> bool:
    """True when ``plan`` is the active plan and already has an owner (a restart keeps that owner)."""
    try:
        loaded = read_plan(root) if (root / ACTIVE).is_file() else None
    except (OSError, ValueError):
        return False
    return loaded is not None and loaded[0].resolve() == plan.resolve() and bool(_load_state(root).get("owner"))


def _cli_start(root: Path, args: list[str], session: str, takeover: bool, resume: bool, unbound: bool = False) -> int:
    if not args:
        sys.stderr.write(
            "usage: igx_stop_guard.py start <plan.md> [--session <id>] [--takeover] [--resume] [--unbound]\n"
        )
        return 2
    plan = Path(args[0]).resolve()
    if not plan.is_file() or not any(not done for done, _ in _steps_of(plan)):
        sys.stderr.write(f"{args[0]}: not found or has no open '- [ ]' step\n")
        return 1
    stopped = _stopped(root)
    if str(plan) in stopped and not resume:
        sys.stderr.write(
            f"plan {plan} was STOPPED by the Operator (not complete); resume only with: start <plan> --resume\n"
        )
        return 4
    reason = _conflict(root, plan, session, takeover)
    if reason:
        sys.stderr.write(reason)
        return 3
    if not session and not unbound and not _owned_restart(root, plan):
        sys.stderr.write(
            "refused: no session to bind (CLAUDE_CODE_SESSION_ID is empty and --session is missing); an unbound plan "
            "holds nobody. Pass --session <id>; Cursor conversations (bound on their first stop) pass --unbound.\n"
        )
        return 5
    if resume and _goal_mode() == "on" and (err := _stop_records(root, plan, session, resume=True)):
        sys.stderr.write(f"plan NOT resumed: the goal record stop could not be cleared ({err}); still stopped\n")
        return 6
    if str(plan) in stopped:
        stopped.pop(str(plan))
        _save_stopped(root, stopped)
    _start(root, plan, session)
    steps = _steps_of(plan)
    sys.stdout.write(f"active plan: {plan} ({sum(1 for d, _ in steps if not d)} open of {len(steps)} steps)\n")
    if not session:
        sys.stdout.write("unbound: no Claude Code session will be held by this plan (Cursor binds on its first stop)\n")
    return 0


def _stop_records(root: Path, plan: Path, session: str, resume: bool = False) -> str:
    """Mode ``on``: the Operator stop (or ``start --resume``) of a plan is the sticky stop (or its removal, through
    ``igx_goal.resume``) of every goal record backed by that plan."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import igx_goal
        import igx_reconcile

        gdir = igx_goal.goals_dir(cwd=root)
        for rec in igx_reconcile._records(gdir):
            if igx_reconcile._same_plan(root, rec, plan):
                igx_goal.resume(gdir, rec["id"]) if resume else igx_goal.stop(gdir, rec["id"], session)
    except Exception as exc:  # noqa: BLE001 - the caller reports it truthfully
        return str(exc) or type(exc).__name__
    return ""


def _cli_stop(root: Path, session: str, takeover: bool) -> int:
    reason = _conflict(root, None, session, takeover)
    if reason:
        sys.stderr.write(reason)
        return 3
    open_n, plan_path = 0, None
    try:
        loaded = read_plan(root) if (root / ACTIVE).is_file() else None
        if loaded is not None and loaded[0].is_file():
            plan_path = loaded[0].resolve()
            open_n = sum(1 for done, _ in loaded[1] if not done)
    except (OSError, ValueError):
        pass
    owner = str(_load_state(root).get("owner") or "")
    _clear(root)
    if plan_path is not None and open_n and _goal_mode() == "on":
        if err := _stop_records(root, plan_path, owner or session):  # the stopped-plans file still holds the stop
            sys.stderr.write(f"goal record not stopped ({err}); the merge applies stopped-plans.json\n")
    if plan_path is not None and open_n:
        stopped = _stopped(root)
        stopped[str(plan_path)] = {"session": owner or session, "open": open_n}
        _save_stopped(root, stopped)
        sys.stdout.write(
            f"plan STOPPED, not complete: {plan_path} ({open_n} open steps); resume only with: start <plan> --resume\n"
        )
        return 0
    sys.stdout.write("active plan cleared\n")
    return 0


def cli(argv: list[str]) -> int:
    command = argv[1]
    if command == "autostart":
        return autostart()
    args, session, takeover, resume, unbound = _cli_flags(argv[2:])
    session = session or os.environ.get("CLAUDE_CODE_SESSION_ID", "").strip()  # the id the hooks get as session_id
    root = find_root() or project_root()
    if command == "start":
        return _cli_start(root, args, session, takeover, resume, unbound)
    if command in ("stop", "cancel"):
        return _cli_stop(root, session, takeover)
    if command == "status":
        loaded = read_plan(root) if (root / ACTIVE).is_file() else None
        if loaded is None:
            sys.stdout.write("no active plan\n")
            return 0
        nxt = next(iter(_open_unblocked(loaded[0], loaded[1])), None)
        owner = str(_load_state(root).get("owner") or "") or "unbound"
        spec = plan_specification(loaded[0]) or "none"
        sys.stdout.write(
            f"active plan: {loaded[0]}; specification: {spec}; next open step: {nxt or 'none'}; owner {owner}\n"
        )
        return 0
    sys.stderr.write(
        "usage: igx_stop_guard.py [start <plan.md> | stop | cancel | status | autostart] [--session <id>]\n"
    )
    return 2


PLANS_DIR = Path("agent-env") / "plans"


def _plan_candidates(data: dict, root: Path) -> list[Path]:
    """Plan files named by an ``ExitPlanMode`` event: path values first, else the repo plan holding the text."""
    found: list[Path] = []
    for part in (data.get("tool_input"), data.get("tool_response")):
        if isinstance(part, dict):
            for key, value in part.items():
                if isinstance(value, str) and ("path" in key.lower() or "file" in key.lower()) and value.strip():
                    path = Path(value.strip())
                    found.append(path if path.is_absolute() else root / path)
    if found:
        return found
    text = ""
    for part in (data.get("tool_input"), data.get("tool_response")):
        if isinstance(part, dict) and isinstance(part.get("plan"), str):
            text = part["plan"].strip()
            break
    if not text or not (root / PLANS_DIR).is_dir():
        return []
    return sorted(p for p in (root / PLANS_DIR).glob("*.md") if text in p.read_text(encoding="utf-8"))


_WRITE_TOOLS = ("Write", "Edit", "MultiEdit")
_MARKING = "Mark steps `- [x]`/`- [!]` as you go; end with PLAN COMPLETE or ESCALATION: <type>."


def _written_plan(data: dict, root: Path) -> Path | None:
    """The ``agent-env/plans/<name>.md`` file (direct child) a ``Write``/``Edit``/``MultiEdit`` event wrote."""
    tool_input = data.get("tool_input")
    raw = tool_input.get("file_path") if isinstance(tool_input, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        return None
    path = Path(raw.strip())
    path = (path if path.is_absolute() else root / path).resolve()
    if path.suffix.lower() != ".md" or path.parent != (root / PLANS_DIR).resolve() or not path.is_file():
        return None
    return path


def _prepared_note(root: Path, plan: Path) -> str:
    note = (
        f"igx stop guard: plan {plan} prepared, NOT started (writing a plan or roadmap never starts it). "
        "Start it only when executing it is your own assigned task: "
        "python scripts/hooks/igx_stop_guard.py start <plan>."
    )
    return note


def _autostart_written(root: Path, data: dict) -> dict | None:
    """``Write``/``Edit``/``MultiEdit`` of a plan: never starts it, only says it was prepared (T-IGX-012-A)."""
    plan = _written_plan(data, root)
    if plan is None:
        return None
    steps = _steps_of(plan)
    if len(steps) < 2 or not any(not done for done, _ in steps):
        return None
    live = _live_plan(root)
    if live is not None and live.resolve() == plan:
        return None  # the live plan itself was edited: keep it and its owner
    note = _prepared_note(root, plan)
    return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": note}}


def autostart_decide(root: Path, data: dict) -> dict | None:
    """``ExitPlanMode`` acceptance makes a multi-step plan the active plan bound to the event session; a written plan
    (``Write``/``Edit``/``MultiEdit``) is only reported as prepared, NOT started (None: nothing to do)."""
    tool = str(data.get("tool_name") or "") if isinstance(data, dict) else ""
    if tool in _WRITE_TOOLS:
        return _autostart_written(root, data)
    if tool != "ExitPlanMode":
        return None
    candidates = _plan_candidates(data, root)
    if not candidates:
        return None
    session = str(data.get("session_id") or "")
    if _held_plan(root) is not None:
        return None  # never take over (or re-announce) a plan that still has open or owned waiting steps
    for plan in candidates:
        if not plan.is_file():
            continue
        steps = _steps_of(plan)
        if len(steps) < 2 or not any(not done for done, _ in steps):
            continue
        if _is_stopped(root, plan):
            note = f"igx stop guard: plan {plan.resolve()} was STOPPED by the Operator; not restarted (use --resume)."
            return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": note}}
        _start(root, plan.resolve(), session)
        note = (
            f"igx stop guard: plan {plan.resolve()} is now the active plan ({sum(1 for d, _ in steps if not d)} open "
            f"of {len(steps)} steps, owner {session or 'unbound'}). {_MARKING}"
        )
        return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": note}}
    return None


def autostart() -> int:
    if os.environ.get("IGX_HOOKS", "").strip().lower() == "off":
        return 0
    try:
        data = json.loads(sys.stdin.read() or "{}")
        if not isinstance(data, dict):
            return 0
        start = Path(str(data.get("cwd") or "") or Path.cwd()).resolve()
        root = find_root(start) or next((p for p in [start, *start.parents] if (p / ".git").exists()), start)
        result = autostart_decide(root, data)
        return _emit(result) if result else 0
    except Exception:  # noqa: BLE001 - fail open: autostart must never break plan acceptance
        return 0


def _marks_of(plan: Path) -> list[tuple[str, str]]:
    """``(mark, step)`` of checkbox steps: ``' '`` open, ``'x'`` done, ``'!'`` blocked (T-IGX-177-A)."""
    out = []
    for line in plan.read_text(encoding="utf-8").splitlines():
        m = _STEP.match(line)
        if m:
            out.append((m.group(1).lower(), m.group(2)))
    return out


def _open_unblocked(plan: Path, steps: list[tuple[bool, str]]) -> list[str]:
    """Open steps the agent can continue with: not done and not marked ``- [!]`` (frontmatter todos as given)."""
    marks = _marks_of(plan) if plan.is_file() else []
    if marks:
        held = _held_by_dependency(marks)
        return [step for index, (mark, step) in enumerate(marks) if mark == " " and index not in held]
    return [step for done, step in steps if not done]


_AFTER = re.compile(r"\bafter:\s*([A-Za-z0-9_.-]+(?:\s*,\s*[A-Za-z0-9_.-]+)*)")


def _step_id(step: str) -> str:
    """The id of a step: its first word without trailing punctuation (``R1``, ``W2-D``)."""
    return step.split(None, 1)[0].rstrip(":.,)") if step.split() else ""


def _held_by_dependency(marks: list[tuple[str, str]]) -> set[int]:
    """Open steps that cannot be continued: ``after: <ids>`` names a ``- [!]`` step, directly or through others.

    Only a blocked step holds its dependants; a heading, an unknown id or an open dependency holds nothing, so a
    step is never excused from continuation by its position in the file.
    """
    blocked = {_step_id(step) for mark, step in marks if mark == "!"}
    held: set[int] = set()
    changed = True
    while changed:
        changed = False
        for index, (mark, step) in enumerate(marks):
            if mark != " " or index in held:
                continue
            match = _AFTER.search(step)
            if match and {name.strip().rstrip(".") for name in match.group(1).split(",")} & blocked:
                held.add(index)
                blocked.add(_step_id(step))
                changed = True
    return held


def _steps_of(plan: Path) -> list[tuple[bool, str]]:
    out = []
    text = plan.read_text(encoding="utf-8")
    for line in text.splitlines():
        m = _STEP.match(line)
        if m:
            # A blocked ``- [!]`` step counts as not done.
            out.append((m.group(1) in "xX", m.group(2)))
    if not out:
        try:
            return _cursor_module().frontmatter_todos(text)
        except ImportError:
            return []
    return out


def main(argv: list[str]) -> int:
    return cli(argv) if len(argv) > 1 else hook()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
