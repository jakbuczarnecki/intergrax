# © Artur Czarnecki. All rights reserved.
"""Reconcile: one pure function from a goal record and injected probes to one decision (shadow only).

Outcomes: ``continue`` (named items or criteria to derive), ``wait`` (only live waits or an Operator stop),
``escalate`` (Operator decision or contradiction), ``verify-goal`` / ``close``. State table and bounds: plan 10.5.
The function reads nothing from disk or network: every observation arrives through ``Probes``.

``shadow_stop`` imports the active plan into a SHADOW record, reconciles with local read-only probes and appends
one comparison line; it can never change the old Stop decision.

Retry bounds (plan 10.5): a dead producer is requeued with attempts + 1 and goes to ``blocked`` once attempts reach
``MAX_ATTEMPTS`` (3). A ``failed`` item is retried when its input changed (counter ``unchanged_retries`` reset); with an
unchanged input it gets exactly ONE more attempt, and a second failure with the same input leads to ``blocked``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

try:
    from scripts.hooks import igx_goal as goal
except ImportError:  # run from the hook directory
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import igx_goal as goal  # type: ignore[no-redef]

MAX_ATTEMPTS = 3
LOG = Path(".tmp") / "session" / "autonomy" / "shadow-reconcile.jsonl"


@dataclass
class Probes:
    now: float
    pid_alive: Callable[[int], bool] = goal.pid_alive
    wait: Callable[[str, str], str] = lambda kind, arg: "live"  # noqa: E731 - satisfied | live | dead
    reservable: Callable[[dict], bool] = lambda item: True  # noqa: E731
    evidence_valid: Callable[[dict], bool] = goal.evidence_valid


@dataclass
class Decision:
    outcome: str
    reason: str = ""
    items: list[str] = field(default_factory=list)
    waits: list[str] = field(default_factory=list)
    derive: list[str] = field(default_factory=list)
    escalation: str = ""
    digest: str = ""
    refuse: bool = False  # a stop is refused only for ``continue`` on a changed digest
    stalled: bool = False  # refusal withheld: unchanged digest or ``stop_hook_active``
    wake: bool = False  # one wake-up must be registered (none stored yet)
    actions: list[dict] = field(default_factory=list)  # item state changes the caller may apply


def progress(rec: dict) -> str:
    state = [
        [[i["id"], i["state"], i.get("attempts", 0), i.get("input"), i.get("head")] for i in rec["items"]],
        [[w["key"], w.get("state")] for w in rec["waits"]],
        [[c["id"], c["state"]] for c in rec["acceptance"]],
        bool(rec["stopped"]),
        len(rec["tests"]),
    ]
    return hashlib.sha1(json.dumps(state).encode()).hexdigest()[:16]  # noqa: S324


def _requeue(it: dict, why: str, release: bool = True) -> dict:
    n = it.get("attempts", 0) + 1
    return {
        "item": it["id"],
        "state": "blocked" if n >= MAX_ATTEMPTS else "ready",
        "attempts": n,
        "why": why,
        "release": release,
    }


def apply_actions(rec: dict, actions: list[dict]) -> None:
    for act in actions:
        item = next(i for i in rec["items"] if i["id"] == act["item"])
        item["state"], item["attempts"] = act["state"], act.get("attempts", item.get("attempts", 0))
        item["last_digest"] = item.get("input")
        if "unchanged_retries" in act:
            item["unchanged_retries"] = act["unchanged_retries"]


def reconcile(rec: dict, probes: Probes, stop_hook_active: bool = False) -> Decision:  # noqa: C901, PLR0912
    dig = progress(rec)
    if err := goal.check_deps(rec["items"]):
        return Decision("escalate", err, escalation="contradiction", digest=dig)
    if rec["stopped"]:
        return Decision("wait", "operator-stop", digest=dig)
    items = {i["id"]: i for i in rec["items"]}
    waits = {w["key"]: w for w in rec["waits"]}
    live: list[str] = []
    operator: list[str] = []
    actions: list[dict] = []
    eff: dict[str, str] = {}

    def wait_state(key: str | None) -> str:
        w = waits.get(key or "")
        if w is None:
            return "dead"
        if w.get("state") == "satisfied":
            return "satisfied"
        state = "live" if w["kind"] == "operator" else probes.wait(w["kind"], w["arg"])
        prod = w.get("producer")
        if state == "live" and prod and not (probes.pid_alive(int(prod["pid"])) and probes.now <= prod["deadline"]):
            return "dead"
        return state

    for it in rec["items"]:
        s = it["state"]
        eff[it["id"]] = s
        if s == "running":
            prod = it.get("producer")
            if not (prod and probes.pid_alive(int(prod["pid"])) and probes.now <= prod["deadline"]):
                actions.append(_requeue(it, "dead-producer"))
            else:
                live.append(it["id"])
        elif s == "waiting":
            st = wait_state(it.get("wait"))
            if st == "satisfied":
                actions.append(
                    {"item": it["id"], "state": "ready", "attempts": it.get("attempts", 0), "why": "wait-satisfied"}
                )
            elif st == "dead":
                actions.append(_requeue(it, "dead-wait"))
            elif waits[it["wait"]]["kind"] == "operator":
                operator.append(waits[it["wait"]]["key"])
            else:
                live.append(waits[it["wait"]]["key"])
        elif s in ("failed", "blocked") and it.get("input") != it.get("last_digest"):
            act = _requeue(it, "input-changed", release=False)  # retried when its input changed
            act["unchanged_retries"] = 0
            actions.append(act)
        elif s == "failed" and it.get("unchanged_retries", 0) < 1:
            n = it.get("attempts", 0) + 1  # unchanged input: ONE more attempt
            actions.append(
                {
                    "item": it["id"],
                    "state": "ready",
                    "attempts": n,
                    "why": "unchanged-retry",
                    "release": False,
                    "unchanged_retries": 1,
                }
            )
        elif s == "failed":
            actions.append(
                {"item": it["id"], "state": "blocked", "attempts": it.get("attempts", 0), "why": "ineffective-retry"}
            )
    for act in actions:
        eff[act["item"]] = act["state"]

    for _ in items:  # dependents of blocked items are blocked-by; independent items continue
        for it in rec["items"]:
            if eff[it["id"]] in ("ready",) and any(eff[d] in ("blocked", "failed", "blocked-by") for d in it["after"]):
                eff[it["id"]] = "blocked-by"
    running = [i for i in rec["items"] if eff[i["id"]] == "running"]
    chosen: list[dict] = []
    starved = False
    for it in rec["items"]:
        if eff[it["id"]] != "ready" or any(eff[d] != "done" for d in it["after"]):
            continue
        if any(goal.scopes_overlap(it["scope"], o["scope"]) for o in [*running, *chosen]):
            continue
        if probes.reservable(it):
            chosen.append(it)
        else:
            starved = True
    has_wake = bool(rec["lease"].get("wakeup"))
    base = {"digest": dig, "actions": actions}
    if chosen:
        refuse = not stop_hook_active and (rec.get("refusal") or {}).get("digest") != dig
        return Decision(
            "continue",
            "ready item",
            items=[c["id"] for c in chosen],
            refuse=refuse,
            stalled=not refuse,
            wake=not refuse and not has_wake,
            **base,
        )
    if starved:
        return Decision("wait", "resources", waits=["resources"], wake=not has_wake, **base)
    pending = [i for i in rec["items"] if eff[i["id"]] != "done"]
    if not pending:
        open_ids = [c["id"] for c in rec["acceptance"] if c["state"] == "open"]
        open_ids += [c["id"] for c in rec["acceptance"] if c["state"] == "met" and not probes.evidence_valid(c)]
        if open_ids or not rec["acceptance"]:
            return Decision(
                "verify-goal",
                "criteria open or evidence invalid" if open_ids else "no criteria",
                derive=open_ids,
                **base,
            )
        return Decision("close", "all items done, all criteria met with valid evidence", **base)
    if live:
        return Decision("wait", "live waits", waits=live, wake=not has_wake, **base)
    if operator:
        return Decision("escalate", "Operator decision", waits=operator, escalation="scope-cost", **base)
    covered = {c for i in rec["items"] for c in i.get("criteria", [])}
    derive = [c["id"] for c in rec["acceptance"] if c["state"] == "open" and c["id"] not in covered]
    if derive:
        refuse = not stop_hook_active and (rec.get("refusal") or {}).get("digest") != dig
        return Decision(
            "continue",
            "derive items from open criteria",
            derive=derive,
            refuse=refuse,
            stalled=not refuse,
            wake=not refuse and not has_wake,
            **base,
        )
    blocked = [f"{i['id']}:{eff[i['id']]}" for i in pending]
    return Decision("escalate", "no ready item, no live wait: " + ", ".join(blocked), escalation="scope-cost", **base)


def digest(rec: dict) -> list[str]:
    """At most 15 lines for SessionStart."""
    items = rec["items"]
    crit = [c["id"] for c in rec["acceptance"] if c["state"] == "open"]
    done = {i["id"] for i in items if i["state"] == "done"}
    ready = [i["id"] for i in items if i["state"] == "ready" and all(d in done for d in i["after"])]
    lines = [
        f"goal {rec['id']}: {rec['order'].splitlines()[0][:100] if rec['order'] else ''}",
        f"lease: {rec['lease']['owner']} epoch {rec['lease']['epoch']}"
        + (" STOPPED by Operator" if rec["stopped"] else ""),
        f"open criteria ({len(crit)}): {', '.join(crit[:8])}",
        f"running: {', '.join(i['id'] for i in items if i['state'] == 'running') or '-'}",
        f"live waits: {', '.join(w['key'] for w in rec['waits'] if w.get('state') == 'live') or '-'}",
        f"dead waits: {', '.join(w['key'] for w in rec['waits'] if w.get('state') == 'dead') or '-'}",
        f"next ready: {', '.join(ready[:5]) or '-'}",
        f"items: {len(done)}/{len(items)} done",
    ]
    return lines[:15]


def local_probes(gdir: Path, now: float | None = None) -> Probes:
    """Read-only local probes: no network, no process start, no reservation."""

    def wait(kind: str, arg: str) -> str:
        if kind != "item" or "/" not in arg:
            return "live"
        other, item = arg.split("/", 1)
        try:
            rec = goal.load(gdir, other)
        except goal.GoalError:
            return "dead"
        found = next((i for i in rec["items"] if i["id"] == item), None)
        return "dead" if found is None else "satisfied" if found["state"] == "done" else "live"

    return Probes(now=time.time() if now is None else now, wait=wait)


def _find_root(start: Path, pointer_cleared: bool = False) -> Path | None:
    for base in (start, *start.parents):
        if (base / ".tmp/session/autonomy/active-plan").is_file():
            return base
        if (base / ".git").exists():
            return base if pointer_cleared else None
    return None


def capture_plan(event: dict) -> str | None:
    """Read the active plan pointer now (call before the old guard decides: ``PLAN COMPLETE`` clears it)."""
    root = _find_root(Path(str(event.get("cwd") or Path.cwd())).resolve())
    if root is None:
        return None
    pointer = (root / ".tmp/session/autonomy/active-plan").read_text(encoding="utf-8").strip().splitlines()
    return pointer[0].strip() if pointer and pointer[0].strip() else None


def _log_line(root: Path, line: dict) -> None:
    log = root / LOG
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")


def _not_this_stop(root: Path, event: dict, session: str) -> str:
    """Reason a Stop is nobody's to refuse: a failed or aborted run, or a session that does not own the plan."""
    if str(event.get("status") or "").strip().lower() in ("error", "aborted"):
        return "allow: status error or aborted"
    if not session:
        return ""
    try:
        state = json.loads((root / ".tmp/session/autonomy/stop-state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    owner = str(state.get("owner") or "") if isinstance(state, dict) else ""
    if session != owner:
        return "allow: the session does not own the plan"
    return ""


def shadow_stop(event: dict, old_decision: str, captured_plan: str | None = None) -> None:
    """Compare the new decision with the old guard's (``block`` or ``allow``); effects only in shadow files."""
    if os.environ.get("IGX_GOAL_MODE", "").strip().lower() != "shadow":
        return
    root = _find_root(Path(str(event.get("cwd") or Path.cwd())).resolve(), pointer_cleared=bool(captured_plan))
    if root is None:
        return
    plan_text = captured_plan if captured_plan else capture_plan(event)
    plan = Path(plan_text) if plan_text else None
    if plan is None:
        return
    plan = plan if plan.is_absolute() else root / plan
    if not plan.is_file():
        return
    session = str(event.get("session_id") or "")
    skip = _not_this_stop(root, event, session)
    if skip:
        _log_line(root, {"time": time.time(), "session": session, "goal": "", "old": old_decision, "new": "allow",
                         "agree": old_decision == "allow", "reason": skip})  # fmt: skip
        return
    gdir = goal.common_dir(root) / "igx-goals-shadow"
    gid = "shadow-" + hashlib.sha1(str(plan).encode()).hexdigest()[:12]  # noqa: S324
    now = time.time()
    with goal.locked(gdir):
        rec = goal.import_plan(gid, plan, session, root, now)
        try:
            rec["refusal"] = goal.load(gdir, gid).get("refusal")
        except goal.GoalError:
            pass
        decision = reconcile(rec, local_probes(gdir, now), bool(event.get("stop_hook_active")))
        if decision.refuse:
            rec["refusal"] = {"digest": decision.digest}
        goal.save(gdir, rec)
    new = "block" if decision.refuse else "allow"
    line = {
        "time": now, "session": session, "goal": gid, "old": old_decision, "new": new,
        "agree": old_decision == new, "reason": f"{decision.outcome}: {decision.reason}",
    }  # fmt: skip
    _log_line(root, line)


# --- mode ``on``: the Stop, SessionStart and SubagentStop entry points (plan 3.2, 3.7) -------------------------------

LIVE_LOG = Path(".tmp") / "session" / "autonomy" / "reconcile.jsonl"
WAKE_INTERVAL = 900.0  # one scheduled wake-up per goal, every 15 minutes (plan 3.4)
_SPEC = re.compile(r"^\s*Specification:\s*`?([^`\s]+)`?\s*$", re.MULTILINE)


def _plan_goal(root: Path, plan: Path, session: str, now: float) -> tuple[Path, dict]:
    """Record of the active plan: imported on first use, re-derived from the plan file on every call.

    The plan file stays the place where steps are marked; lease, refusal digest and test evidence carry over.
    The Operator stop is read from ``stopped-plans.json`` by ``import_plan`` (sticky until ``start --resume``).
    """
    gdir = goal.goals_dir(cwd=root)
    gid = "plan-" + hashlib.sha1(str(plan.resolve()).encode()).hexdigest()[:12]  # noqa: S324
    rec = goal.import_plan(gid, plan, session, root, now)
    try:
        prior = goal.load(gdir, gid)
    except goal.GoalError:
        return gdir, rec
    for key in ("refusal", "tests", "acceptance", "created"):
        rec[key] = prior.get(key, rec[key])
    lease = prior["lease"]
    if lease["owner"] != session:  # ownership moved through the CLI: a new epoch, the old owner fails fencing
        seen = [*lease.get("sessions", []), session]
        lease = {**lease, "owner": session, "epoch": lease["epoch"] + 1, "sessions": seen}
    rec["lease"] = {**lease, "heartbeat": now}
    return gdir, rec


def _live_log(root: Path, line: dict) -> None:
    try:
        _log_line_to(root / LIVE_LOG, line)
    except OSError:
        pass


def _log_line_to(path: Path, line: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")


def _block_reason(rec: dict, decision: Decision) -> str:
    titles = {i["id"]: i.get("title", i["id"]) for i in rec["items"]}
    names = "; ".join(f"{k}: {titles.get(k, k)[:100]}" for k in decision.items[:3]) or ", ".join(decision.derive[:3])
    return (
        f"Ready plan step: {names}. Continue it, or another independent ready step. A step that waits on an executor, "
        "reviewer, CI or the Operator is `- [!] <step> - waiting: <who>`; a finished step is `- [x]`. "
        "Stop only with ESCALATION: <type>, or when nothing unblocked is left."
    )


UNSIGNALLED = ("operator", "pr-merged", "checks")  # waits the host never signals by itself
_WAKE_REASON = (
    "This turn ends on a wait the host does not signal (Operator, PR merge or CI result) and goal {goal} has no "
    "wake-up. Register ONE scheduled wake-up for this goal with the session's native scheduler ({interval} minutes, "
    "fires when idle, prompt: run `igx_goal status {goal}` and reconcile), record it with `igx_goal wake {goal} "
    "--job <job id> --session <session> --epoch <epoch>`, then end the turn with `WAITING: <what>`. Without a "
    "scheduler tool record `--job none` and end with `WAITING:`."
)


def _needs_wakeup(rec: dict, decision: Decision, stop_hook_active: bool) -> bool:
    """Refuse once per digest when the turn ends on an unsignalled wait and the goal has no wake-up recorded."""
    if stop_hook_active or rec["stopped"] or rec["lease"].get("wakeup"):
        return False
    if decision.outcome not in ("wait", "escalate") or (rec.get("refusal") or {}).get("digest") == decision.digest:
        return False
    waits = {w["key"]: w for w in rec["waits"]}
    for it in rec["items"]:
        w = waits.get(it.get("wait") or "")
        if it["state"] == "waiting" and w and w["kind"] in UNSIGNALLED and not w.get("producer"):
            if w.get("state") != "satisfied":
                return True
    return False


def live_stop(event: dict) -> dict | None:  # noqa: C901
    """Stop decision in mode ``on``: ``None`` allows; a ``{"decision": "block", ...}`` dict refuses this stop.

    Non-owners and ``error`` / ``aborted`` stops are nobody's to refuse. A refusal is issued only for a ready item and
    only once per progress digest; ``stop_hook_active`` withholds it. The record grants nothing: it can only refuse.
    """
    root = _find_root(Path(str(event.get("cwd") or Path.cwd())).resolve())
    plan_text = capture_plan(event) if root is not None else None
    if root is None or not plan_text:
        return None
    plan = Path(plan_text)
    plan = plan if plan.is_absolute() else root / plan
    if not plan.is_file():
        return None
    session = str(event.get("session_id") or "")
    skip = _not_this_stop(root, event, session)
    if skip:
        _live_log(root, {"time": time.time(), "session": session, "new": "allow", "reason": skip})
        return None
    now = time.time()
    gdir = goal.goals_dir(cwd=root)
    with goal.locked(gdir):
        gdir, rec = _plan_goal(root, plan, session, now)
        decision = reconcile(rec, local_probes(gdir, now), bool(event.get("stop_hook_active")))
        apply_actions(rec, decision.actions)
        if decision.refuse:
            rec["refusal"] = {"digest": decision.digest}
        wake_refuse = _needs_wakeup(rec, decision, bool(event.get("stop_hook_active")))
        if wake_refuse:  # never recorded here: only the session registers and records its scheduler job
            rec["refusal"] = {"digest": decision.digest}
        finished = decision.outcome in ("verify-goal", "close") and not rec["acceptance"]
        if finished:
            rec["status"] = "done"
        goal.save(gdir, rec)
    _live_log(
        root,
        {
            "time": now, "session": session, "goal": rec["id"], "new": "block" if decision.refuse or wake_refuse else "allow",  # noqa: E501
            "reason": f"{decision.outcome}: {decision.reason}", "stalled": decision.stalled,
        },
    )  # fmt: skip
    if finished:  # every step of the plan is done: the plan pointer and its stop state are cleared
        for rel in (Path(".tmp/session/autonomy/active-plan"), Path(".tmp/session/autonomy/stop-state.json")):
            (root / rel).unlink(missing_ok=True)
        return None
    if wake_refuse:
        return {"decision": "block", "reason": _WAKE_REASON.format(goal=rec["id"], interval=int(WAKE_INTERVAL // 60))}
    return {"decision": "block", "reason": _block_reason(rec, decision)} if decision.refuse else None


RESUMED = (
    "Session resumed after a restart: background commands and sub-agents started before it no longer run and will "
    "send no notification (unless listed below as running). Do not wait for them. Use finished results as they are; "
    "rerun only what has no result."
)
COMPACTED = (
    "Context was compacted, nothing was restarted: background commands and sub-agents started earlier still run "
    "and will notify. Do not start them again and do not wait in a loop."
)


def _git_root(start: Path) -> Path | None:
    return next((p for p in (start, *start.parents) if (p / ".git").exists()), None)


def task_state_for(cwd: Path, source: str) -> str | None:
    """What happened to background work, by event: a restart ended it, a compaction did not; plus recorded states."""
    if source not in ("resume", "compact"):
        return None
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import igx_bounded  # noqa: PLC0415

    directory = (_git_root(cwd.resolve()) or cwd) / igx_bounded.TASK_DIR
    if source == "resume":
        found = igx_bounded.records(directory)  # a record left running by a dead wrapper becomes cancelled
    else:
        found = igx_bounded.snapshot(directory)  # read only: the wrappers still run
    found = sorted(found, key=lambda record: str(record.get("started") or ""), reverse=True)[:20]
    states = "; ".join(igx_bounded.line_for(record) for record in found)
    head = RESUMED if source == "resume" else COMPACTED
    return f"{head} Recorded tasks: {states}." if states else head


def _goal_digest(payload: dict) -> str:
    root = _find_root(Path(str(payload.get("cwd") or Path.cwd())).resolve())
    plan_text = capture_plan(payload) if root is not None else None
    if root is None or not plan_text:
        return ""
    plan = Path(plan_text)
    plan = plan if plan.is_absolute() else root / plan
    if not plan.is_file():
        return ""
    _, rec = _plan_goal(root, plan, str(payload.get("session_id") or ""), time.time())  # read only: nothing is saved
    spec = _SPEC.search(plan.read_text(encoding="utf-8", errors="replace"))
    lines = [*digest(rec)[:7], f"plan: {plan}" + (f"; specification: {spec.group(1)}" if spec else "")]
    return "\n".join(lines[:15])


def session_start(payload: dict) -> dict | None:
    """SessionStart digest of the active goal (at most 15 lines) and the background-task line; resets the read epoch."""
    if str(payload.get("source") or "") in ("compact", "resume") and payload.get("session_id"):
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import igx_read_guard  # noqa: PLC0415

            igx_read_guard.reset_epoch(str(payload.get("session_id") or ""))
        except Exception:  # noqa: BLE001, S110 - an advisory reset must never break a session
            pass
    text = ""
    with contextlib.suppress(Exception):  # the digest is an extra: its failure must not cost the task line
        text = _goal_digest(payload)
    if os.environ.get("IGX_TOKEN_HOOKS", "").strip() != "0":
        with contextlib.suppress(Exception):
            state = task_state_for(Path(str(payload.get("cwd") or Path.cwd())), str(payload.get("source")))
            text = f"{text}\n{state}".strip() if state else text
    return {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": text}} if text else None


def sweep_command(payload: dict) -> list[str] | None:
    """Command of the worktree sweep for the finished session (and sub-agent), or None when there is nothing to do."""
    worker = Path(__file__).resolve().with_name("igx_worktree_lifecycle.py")
    session = str(payload.get("session_id") or "")
    if not session or not worker.is_file():
        return None
    argv = [sys.executable, str(worker), "reclaim", "--scope", "session", "--session", session, "--quiet"]
    argv += ["--delay-s", "5"]
    agent = str(payload.get("agent_id") or "")
    if agent:
        argv += ["--agent", agent]
    return argv


def sweep(payload: dict) -> None:
    """Worktree sweep of a finished sub-agent or session: detached, never blocks, every refusal rule of the worker."""
    import subprocess  # noqa: PLC0415

    argv = sweep_command(payload)
    if argv is None:
        return
    cwd = str(payload.get("cwd") or os.getcwd())
    try:
        done = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],  # noqa: S607
            cwd=cwd, capture_output=True, text=True, encoding="utf-8", check=False, timeout=20,
        )  # fmt: skip
        out = done.stdout.strip()
        main_dir = str(Path(out).parent) if done.returncode == 0 and out else cwd
    except (OSError, subprocess.TimeoutExpired):
        main_dir = cwd
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(  # noqa: S603
        argv, cwd=main_dir if Path(main_dir).is_dir() else None, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags, close_fds=True,
    )  # fmt: skip


def main(argv: list[str]) -> int:
    """Hook entry: ``session-start`` (SessionStart) and ``subagent-stop`` (SubagentStop); both fail open."""
    if os.environ.get("IGX_HOOKS", "").strip().lower() == "off" or goal.mode() == "off":
        return 0
    try:
        raw = sys.stdin.read() or "{}"
        payload = json.loads(raw)
        payload = payload if isinstance(payload, dict) else {}
        if argv[1:2] == ["session-start"]:
            out = session_start(payload)
            if out:
                sys.stdout.write(json.dumps(out))
        elif argv[1:2] == ["subagent-stop"]:
            sweep(payload)
    except Exception:  # noqa: BLE001, S110 - a hook must never fail the session
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
