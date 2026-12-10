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

import hashlib
import json
import os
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
    if os.environ.get("IGX_GOAL_MODE", "").strip().lower() not in ("", "shadow"):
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
