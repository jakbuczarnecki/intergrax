# © Artur Czarnecki. All rights reserved.
"""Plan-driven Stop hook: keep an agent working while its active plan has open steps (stdlib only).

The active plan is named in the one-line file ``.tmp/session/autonomy/active-plan`` (a path to a
markdown plan with ``- [ ]`` / ``- [x]`` step lists). Without that file the hook allows every stop.

Hook mode (no arguments, Claude Code ``Stop`` event or Cursor native ``stop``, JSON on stdin):

* allow when ``status`` is ``error`` or ``aborted`` (a failed or cancelled run is never continued);
* allow when no visible assistant text exists (payload or transcript tail), because an escalation
  cannot be told apart from an ordinary stop;
* owner binding (T-IGX-177-A): the first event with a ``session_id`` records the owner (or ``start --session`` /
  ``autostart`` bind it), and events of another ``session_id`` are allowed silently (another session's stop is not
  this plan's). T-IGX-178-A: while the active plan has an unblocked open step, ``start`` of another plan and
  ``stop`` are refused unless ``--session`` names the recorded owner or ``--takeover`` is given (an explicit,
  Operator-directed takeover); restarting the same plan keeps the owner. So a second session in the same checkout
  neither takes the plan over nor silences it by accident (a process control: the flags are self-asserted);
* a step ``- [!] <step> - <reason>`` is blocked: not open for continuation and not done;
* allow when that text starts with ``WAITING:`` (the plan stays active);
* an ``ESCALATION:`` without one of the five Operator types (architecture, scope-cost, contradiction,
  forbidden-action, missing-access) is blocked once; the same stop again passes (no loop);
* ``ESCALATION:`` while an unblocked open step remains is blocked once ("mark the escalated step ``- [!]`` and
  continue with the next independent step"); otherwise allowed (the plan stays active);
* ``PLAN COMPLETE`` clears the active plan only when every step is done; with an unblocked open step it is blocked
  with the open step named, and with a blocked ``- [!]`` step it is refused (the plan stays active: report
  ``ESCALATION: <type>`` or ``WAITING: <operator action>`` or finish the blocked step);
* allow when no unblocked open step is left (the plan is cleared when every step is done, kept when some is blocked);
* otherwise continue with the next open step.

Claude-shaped input (non-empty ``last_assistant_message``) continues with ``decision: block`` and
``reason`` only. Cursor-native input (no such message) is decided by ``igx_cursor_stop.py`` (plan
ownership, end markers, stall states) and continues with ``followup_message`` only; it also reads
Cursor plan files with frontmatter ``todos:``. This generic guard is not registered in Cursor:
``.cursor/hooks.json`` registers only ``scripts/hooks/igx_sdd_cursor_stop.cmd`` (``loop_limit: 5``).
A numeric ``loop_limit`` that drops further follow-ups leaves the plan active; that is not
``PLAN COMPLETE``.

Loop limit: the third consecutive block without any checkbox change is allowed once with a warning
(and the counter resets), so the hook can never spin forever. A second delivery of the same
``conversation_id`` and ``generation_id`` does not advance the counter. Any error allows the stop.
``IGX_HOOKS=off`` disables it.

Root (T-IGX-178-A): ``find_root`` walks from the cwd up to the nearest directory with ``.git`` (a worktree's
``.git`` file counts) and never beyond, so each worktree has its own active plan and a worktree nested under another
checkout never sees that checkout's plan; ``CLAUDE_PROJECT_DIR`` is used only when the cwd is in no checkout.

Autostart (T-IGX-178-A, Claude Code ``PostToolUse`` hook on ``ExitPlanMode`` and ``Write|Edit|MultiEdit`` in
``.claude/settings.json``, argument ``autostart``): when an accepted plan is a multi-step checkbox plan (at least two
steps, one open) and no active plan with an unblocked open step exists in that checkout, it becomes the active plan
bound to the event ``session_id``.
The plan file is taken from a path in the tool input/response, else the ``agent-env/plans/*.md`` file that contains
the accepted plan text. Outside Plan Mode the same hook runs on ``Write``/``Edit``/``MultiEdit``: a written
``*.md`` file directly under ``<root>/agent-env/plans/`` that is a multi-step checkbox plan with an open step is checked
against the shared mandate contract (``scripts/governance/mandate.py``): its own single ``Mandate:`` line must be
``Mandate: governance/mandates/M-NNN.yaml`` and that mandate must load at ``refs/remotes/origin/development`` and be
valid for ``implement`` today. No mandate is ever picked automatically. Valid: the guard starts and the model gets
``igx stop guard ACTIVE: plan ..., mandate M-NNN, ...`` as PostToolUse context. Otherwise (no line, malformed line,
several lines, mandate absent, expired or not permitting ``implement``) it does not start; the model gets ``igx stop
guard NOT ACTIVE: <contract error>`` (PostToolUse ``decision: block`` plus context) and the one pending entry
``.tmp/session/autonomy/pending-plan.json`` ``{plan, session, reason}`` is written. A start clears it; a plan with no
open step clears its own entry. While no plan is active, a Stop of the pending session (or any session when the entry
has none) with an unblocked open step in that plan is blocked with the pending reason; ``WAITING:`` and
``ESCALATION:`` pass; after ``MAX_BLOCKS`` blocks without progress one stop is allowed with an ``emergency stop, plan
NOT complete`` system message (the entry stays). A live plan with an unblocked open step is never replaced; restarting
the same plan keeps its owner. Internal errors allow (fail open), but a detected ``Mandate:`` line whose check fails
is reported NOT ACTIVE. Cursor: the generic guard is not registered there, so no autostart.

CLI mode (used by the ``/igx-run-plan`` skill)::

    python scripts/hooks/igx_stop_guard.py start <plan.md> [--session <id>] [--takeover]
    python scripts/hooks/igx_stop_guard.py stop [--session <id>] [--takeover]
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
PENDING = Path(".tmp") / "session" / "autonomy" / "pending-plan.json"
MAX_BLOCKS = 3
_TAIL_BYTES = 65536
_STEP = re.compile(r"^\s*[-*]\s+\[( |x|X|!)\]\s+(.*\S)\s*$")


def find_root(start: Path | None = None) -> Path | None:
    """Directory that holds ``.tmp/session/autonomy/active-plan`` (or a pending, not activated plan): project dir
    variable, else the cwd and its parents up to the nearest checkout root (``.git``), never beyond it (T-IGX-178-A
    worktree isolation)."""
    here = (start or Path.cwd()).resolve()
    for base in [here, *here.parents]:
        if (base / ACTIVE).is_file() or (base / PENDING).is_file():
            return base
        if (base / ".git").exists():
            return None  # the nearest checkout (worktree) wins over the project dir variable
    env = os.environ.get("CLAUDE_PROJECT_DIR")
    if env and ((Path(env) / ACTIVE).is_file() or (Path(env) / PENDING).is_file()):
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


def _load_pending(root: Path) -> dict:
    try:
        data = json.loads((root / PENDING).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and isinstance(data.get("plan"), str) else {}
    except (OSError, ValueError):
        return {}


def _save_pending(root: Path, plan: Path, session: str, reason: str) -> None:
    """One pending entry (overwritten): a plan that was written but not activated, and why."""
    try:
        (root / PENDING).parent.mkdir(parents=True, exist_ok=True)
        payload = {"plan": str(plan), "session": session, "reason": reason}
        (root / PENDING).write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass


def _clear_pending(root: Path, plan: Path | None = None) -> None:
    """Remove the pending entry (only when it names ``plan``, if given)."""
    if plan is not None:
        named = _load_pending(root).get("plan")
        if not named or Path(named).resolve() != plan.resolve():
            return
    try:
        (root / PENDING).unlink()
    except OSError:
        pass


def _decide_pending(root: Path, data: dict) -> dict | None:
    """No active plan: block the owning session's stop while a written, not activated plan has open steps."""
    pending = _load_pending(root)
    if not pending:
        return None
    owner = str(pending.get("session") or "")
    sid = str(data.get("session_id") or "")
    if owner and sid and sid != owner:
        return None  # another session's stop is not this plan's
    if str(data.get("status") or "").strip().lower() in ("error", "aborted"):
        return None
    plan = Path(pending["plan"])
    plan = plan if plan.is_absolute() else root / plan
    if not plan.is_file():
        _clear_pending(root)
        return None
    steps = _steps_of(plan)
    open_steps = _open_unblocked(plan, steps)
    if not open_steps:
        if not any(not done for done, _ in steps):
            _clear_pending(root)
        return None
    text = _visible_message(data)
    if not text or text.startswith(("WAITING:", "ESCALATION:")):
        return None
    state = _load_state(root)
    signature = f"pending|{plan}|{sum(1 for done, _ in steps if done)}|{len(open_steps)}"
    blocks = int(state.get("blocks", 0)) + 1 if state.get("signature") == signature else 1
    why = str(pending.get("reason") or "not activated")
    if blocks >= MAX_BLOCKS:
        _save_state(root, {})
        return {
            "systemMessage": (
                f"igx stop guard: emergency stop, plan NOT complete: plan {plan} is not active ({why[:200]}); "
                f"{MAX_BLOCKS} blocks without progress, allowing this stop once."
            )
        }
    _save_state(root, {"signature": signature, "blocks": blocks})
    reason = (
        f"Plan {plan} is not active: {why[:300]}. Fix the `Mandate:` line (see the contract) and save the plan, or "
        "ESCALATION: missing_access if no valid mandate covers it."
    )
    return {"decision": "block", "reason": reason}


_ESCALATION_TYPE_RE = re.compile(
    r"\s*<?(?:architectur\w*|scope(?:[-_ ]?cost)?|cost|contradiction|forbidden(?:[-_ ]?action)?|"
    r"missing[-_ ]?access|access)\b",
    re.IGNORECASE,
)


def _escalation_type_ok(text: str) -> bool:
    """``ESCALATION:`` must name one of the five Operator types (architecture, scope-cost, contradiction,
    forbidden-action, missing-access); anything else is a procedural question the agent decides itself."""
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


def decide(root: Path, data: dict) -> dict | None:
    """Hook decision as a JSON-able dict, or None to allow silently."""
    if not isinstance(data, dict):
        return None
    if not (root / ACTIVE).is_file():
        return None if _native_cursor(data) else _decide_pending(root, data)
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
        owner = state["owner"] = sid
        _save_state(root, state)
    elif sid and sid != owner:
        return None  # another session's stop is not this plan's
    keep = {"owner": owner} if owner else {}
    text = _visible_message(data)
    if not text:
        return None
    plan, steps = loaded
    open_steps = _open_unblocked(plan, steps)
    signature = f"{plan}|{sum(1 for done, _ in steps if done)}|{len(open_steps)}"
    if text.startswith("WAITING:"):
        _save_state(root, keep)
        return None
    if text.startswith("ESCALATION:") and not _escalation_type_ok(text) and state.get("bad_escalation") != signature:
        _save_state(root, {**keep, "bad_escalation": signature})
        reason = (
            "Not an Operator escalation type. Decide procedural choices (review recording, tests, retry, next task, "
            "reversible steps) from the rules and continue; Operator-reserved merges are reported with "
            "`WAITING: operator merge PR #<n>`. Types: architecture, scope-cost, contradiction, forbidden-action, "
            "missing-access."
        )
        return {"followup_message": reason} if _native_cursor(data) else {"decision": "block", "reason": reason}
    if text.startswith("ESCALATION:"):
        if not open_steps or state.get("escalated") == signature:
            _save_state(root, keep)
            return None
        reason = (
            f"Open independent plan step: {open_steps[0][:160]}. Mark the escalated step `- [!] <step> - <reason>` "
            "and continue with the next independent step."
        )
        result = {"decision": "block", "reason": reason}
        _save_state(root, {**keep, "escalated": signature, "signature": signature, "blocks": 1})
        return result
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
        result = {"followup_message": reason} if _native_cursor(data) else {"decision": "block", "reason": reason}
        _save_state(root, {**keep, "signature": pc_sig, "blocks": pc_blocks})
        return result
    if not open_steps:
        if not any(not done for done, _ in steps):
            _clear(root)
        return None
    event = _event_key(data, signature)
    tracked = bool(data.get("conversation_id") or data.get("generation_id"))
    if tracked and state.get("last_event") == event and isinstance(state.get("last_result"), dict):
        return state["last_result"]
    blocks = int(state.get("blocks", 0)) + 1 if state.get("signature") == signature else 1
    if blocks >= MAX_BLOCKS:
        result = {
            "systemMessage": (
                f"igx stop guard: {MAX_BLOCKS} blocks without progress on '{open_steps[0][:80]}'; "
                "allowing this stop once. The plan is still active (`/igx-run-plan stop` ends it)."
            )
        }
        _save_state(root, {**keep, "last_event": event, "last_result": result} if tracked else keep)
        return result
    if text.startswith("PLAN COMPLETE"):
        reason = (
            f"PLAN COMPLETE refused: open plan step: {open_steps[0][:160]}. Finish it, or mark it "
            "`- [!] <step> - <reason>` when blocked, and continue."
        )
    else:
        reason = f"Open plan step: {open_steps[0][:160]}. Continue; stop only with ESCALATION: <type> or PLAN COMPLETE."
    result = {"followup_message": reason} if _native_cursor(data) else {"decision": "block", "reason": reason}
    _save_state(
        root,
        {**keep, "signature": signature, "blocks": blocks, "last_event": event, "last_result": result},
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


def hook() -> int:
    if os.environ.get("IGX_HOOKS", "").strip().lower() == "off":
        return 0
    try:
        data = json.loads(sys.stdin.read() or "{}")
        if not isinstance(data, dict):
            return 0
        _note_keys(data)
        root = _discover_root(data)
        if root is None:
            return 0
        result = decide(root, data)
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


def _conflict(root: Path, plan: Path | None, session: str, takeover: bool) -> str:
    """Why ``start``/``stop`` may not replace or clear the live plan of another session (empty when allowed)."""
    live = _live_plan(root)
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
    _clear_pending(root)


def _cli_flags(args: list[str]) -> tuple[list[str], str, bool]:
    rest, session, takeover, i = [], "", False, 0
    while i < len(args):
        if args[i] == "--takeover":
            takeover = True
        elif args[i] == "--session" and i + 1 < len(args):
            session = args[i + 1]
            i += 1
        else:
            rest.append(args[i])
        i += 1
    return rest, session, takeover


def cli(argv: list[str]) -> int:
    command = argv[1]
    if command == "autostart":
        return autostart()
    args, session, takeover = _cli_flags(argv[2:])
    root = find_root() or project_root()
    if command == "start":
        if not args:
            sys.stderr.write("usage: igx_stop_guard.py start <plan.md> [--session <id>] [--takeover]\n")
            return 2
        plan = Path(args[0]).resolve()
        if not plan.is_file() or not any(not done for done, _ in _steps_of(plan)):
            sys.stderr.write(f"{args[0]}: not found or has no open '- [ ]' step\n")
            return 1
        reason = _conflict(root, plan, session, takeover)
        if reason:
            sys.stderr.write(reason)
            return 3
        _start(root, plan, session)
        steps = _steps_of(plan)
        sys.stdout.write(f"active plan: {plan} ({sum(1 for d, _ in steps if not d)} open of {len(steps)} steps)\n")
        return 0
    if command == "stop":
        reason = _conflict(root, None, session, takeover)
        if reason:
            sys.stderr.write(reason)
            return 3
        _clear(root)
        sys.stdout.write("active plan cleared\n")
        return 0
    if command == "status":
        loaded = read_plan(root) if (root / ACTIVE).is_file() else None
        if loaded is None:
            sys.stdout.write("no active plan\n")
            return 0
        nxt = next(iter(_open_unblocked(loaded[0], loaded[1])), None)
        sys.stdout.write(f"active plan: {loaded[0]}; next open step: {nxt or 'none'}\n")
        return 0
    sys.stderr.write("usage: igx_stop_guard.py [start <plan.md> | stop | status | autostart] [--session <id>]\n")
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
TRUSTED_REF = "refs/remotes/origin/development"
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


def _mandate_contract():
    """``scripts/governance/mandate.py`` (the shared mandate contract), loaded by file path next to this hook."""
    import importlib.util

    name = "igx_stop_guard_mandate_contract"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[1] / "governance" / "mandate.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"mandate contract not found at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve their module through sys.modules
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _git(root: Path, *args: str) -> tuple[int, str]:
    import subprocess

    done = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, encoding="utf-8", timeout=20, check=False
    )
    return done.returncode, done.stdout


def _trusted_ref(contract, root: Path):
    """Mandate reader bound to ``origin/development`` (same shape as ``agent_merge.trusted_base``)."""

    def show_at(rev: str, path: str) -> str | None:
        code, out = _git(root, "show", f"{rev}:{path}")
        return out if code == 0 else None

    def is_ancestor(ancestor: str, descendant: str) -> bool:
        return _git(root, "merge-base", "--is-ancestor", ancestor, descendant)[0] == 0

    return contract.TrustedRef(TRUSTED_REF, show_at, is_ancestor)


def _trusted_mandates(root: Path) -> list[str]:
    try:
        code, out = _git(root, "ls-tree", "--name-only", TRUSTED_REF, "governance/mandates/")
    except Exception:  # noqa: BLE001 - information only
        return []
    if code != 0:
        return []
    return sorted(line.strip() for line in out.splitlines() if re.search(r"/M-\d{3}\.yaml$", line.strip()))


def _plan_mandate(root: Path, text: str) -> tuple[str | None, str | None]:
    """``(mandate id, None)`` when the plan's own ``Mandate:`` line names a mandate valid for ``implement`` today at
    the trusted ref; ``(None, None)`` without a ``Mandate:`` line; else ``(None, contract error)``. Never picks or
    widens a mandate."""
    from datetime import date

    try:
        contract = _mandate_contract()
        path, err = contract.ticket_mandate_ref(text)
        if err:
            return None, err
        if path is None:
            return None, None
        mandate, errors = contract.load_trusted(_trusted_ref(contract, root), path)
        if mandate is None:
            return None, "; ".join(errors) or f"mandate {path} could not be loaded"
        errors = contract.mandate_errors(mandate, date.today(), "implement")
        return (None, "; ".join(errors)) if errors else (mandate.id, None)
    except Exception as exc:  # noqa: BLE001 - a detected Mandate: line is never dropped silently
        if not re.search(r"^Mandate:", text.replace("\r\n", "\n"), re.MULTILINE):
            raise
        return None, f"mandate check failed: {type(exc).__name__}: {exc}"


def _not_active(root: Path, plan: Path, session: str, error: str | None) -> dict:
    """Feedback the model sees (PostToolUse block + context) and the pending entry the Stop path enforces."""
    if error is None:
        reason = (
            "igx stop guard NOT ACTIVE: plan has no `Mandate:` line; add the line for the authorizing mandate, or "
            "register an approved plan with `python scripts/hooks/igx_stop_guard.py start <plan>`"
        )
        pending = "plan has no `Mandate:` line"
    else:
        known = ", ".join(_trusted_mandates(root)) or "none"
        reason = (
            f"igx stop guard NOT ACTIVE: {error}. Fix the plan line to `Mandate: governance/mandates/M-NNN.yaml` "
            "naming the mandate that authorizes this work (do not guess another mandate), then save the plan again. "
            f"(Information only, no automatic choice: mandates at {TRUSTED_REF}: {known}.)"
        )
        pending = error
    _save_pending(root, plan, session, pending)
    text = f"{reason} Plan: {plan}."
    return {
        "decision": "block",
        "reason": text,
        "hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": text},
    }


def _autostart_written(root: Path, data: dict) -> dict | None:
    """``Write``/``Edit``/``MultiEdit`` of a plan: start it under its own valid mandate, else say why not."""
    plan = _written_plan(data, root)
    if plan is None:
        return None
    steps = _steps_of(plan)
    if not any(not done for done, _ in steps):
        _clear_pending(root, plan)
        return None
    if len(steps) < 2:
        return None
    live = _live_plan(root)
    if live is not None and live.resolve() == plan:
        return None  # the live plan itself was edited: keep it and its owner
    session = str(data.get("session_id") or "")
    mandate_id, error = _plan_mandate(root, plan.read_text(encoding="utf-8"))
    if mandate_id is None:
        return _not_active(root, plan, session, error)
    if live is not None:
        return None  # never take over (or re-announce) another plan that still has open steps
    _start(root, plan, session)
    note = (
        f"igx stop guard ACTIVE: plan {plan}, mandate {mandate_id}, {sum(1 for d, _ in steps if not d)} open of "
        f"{len(steps)} steps, owner {session or 'first stop event'}. {_MARKING}"
    )
    return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": note}}


def autostart_decide(root: Path, data: dict) -> dict | None:
    """Make an accepted multi-step plan (``ExitPlanMode``) or a written plan under a valid mandate (``Write``/``Edit``/
    ``MultiEdit`` of ``agent-env/plans/<name>.md``) the active plan bound to the event session (None: nothing to
    do). A written plan that is not activated returns NOT ACTIVE feedback and a pending entry."""
    tool = str(data.get("tool_name") or "") if isinstance(data, dict) else ""
    if tool in _WRITE_TOOLS:
        return _autostart_written(root, data)
    if tool != "ExitPlanMode":
        return None
    candidates = _plan_candidates(data, root)
    if not candidates:
        return None
    session = str(data.get("session_id") or "")
    if _live_plan(root) is not None:
        return None  # never take over (or re-announce) a plan that still has open steps
    for plan in candidates:
        if not plan.is_file():
            continue
        steps = _steps_of(plan)
        if len(steps) < 2 or not any(not done for done, _ in steps):
            continue
        _start(root, plan.resolve(), session)
        note = (
            f"igx stop guard: plan {plan.resolve()} is now the active plan ({sum(1 for d, _ in steps if not d)} open "
            f"of {len(steps)} steps, owner {session or 'first stop event'}). {_MARKING}"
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
        return [step for mark, step in marks if mark == " "]
    return [step for done, step in steps if not done]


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
