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
import subprocess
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
    refresh_remote: Callable[[], bool] = lambda: False  # noqa: E731 - refresh origin/development once; True if it ran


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
        [[w["key"], w.get("state"), w.get("text")] for w in rec["waits"]],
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


def apply_actions(rec: dict, actions: list[dict], gdir: Path | None = None) -> list[str]:
    """Apply the item state changes; with ``gdir`` (the caller holds its lock) also every reservation release the
    actions name, through ``goal.release_held``. Returns the released reservation ids."""
    released: list[str] = []
    for act in actions:
        item = next(i for i in rec["items"] if i["id"] == act["item"])
        item["state"], item["attempts"] = act["state"], act.get("attempts", item.get("attempts", 0))
        item["last_digest"] = item.get("input")
        if "unchanged_retries" in act:
            item["unchanged_retries"] = act["unchanged_retries"]
        if act.get("release") and gdir is not None:
            released += goal.release_held(gdir, f"{rec['id']}/{act['item']}")
    return released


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
            # a process producer lives while its pid does; a sub-agent (no pid) while its session owns the goal
            if not goal.producer_live(rec, it.get("producer"), probes.now, probes.pid_alive):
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
        elif s in ("failed", "blocked") and not it.get("held") and it.get("input") != it.get("last_digest"):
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
        if probes.reservable({**it, "goal": rec["id"]}):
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
    if not pending and rec.get("spec_drift"):  # the pinned specification changed: never close over the old scope
        return Decision("verify-goal", "specification revision changed", derive=["spec-sync"], **base)
    if not pending:
        open_ids = [c["id"] for c in rec["acceptance"] if c["state"] == "open"]
        stale = [c for c in rec["acceptance"] if c["state"] == "met" and not probes.evidence_valid(c)]
        if stale and not open_ids and probes.refresh_remote():  # only evidence blocks closing: one bounded refresh
            stale = [c for c in stale if not probes.evidence_valid(c)]
        open_ids += [c["id"] for c in stale]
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
    flags = []  # the lines the SessionStart digest must keep (it shows only the first 7): right after the goal line
    if rec.get("spec_drift"):
        flags.append(f"SPECIFICATION CHANGED: {rec['spec_drift']['path']} (igx_goal spec-sync)")
    if rec.get("recovery"):
        flags.append(f"NEEDS RECOVERY: {rec['recovery']['reason']} - resume it (/igx-run-plan), do not start over")
    lines[1:1] = flags
    return lines[:15]


FETCH_PAUSE = 300.0  # the remote-tracking ref is refreshed at most this often (never on every Stop)
FETCH_TIMEOUT = 20


def _dev_ref(git_dir: Path) -> str:
    """``origin/development`` (merged state); the local branch only when there is no remote-tracking ref at all."""
    done = subprocess.run(  # noqa: S603
        ["git", "--git-dir", str(git_dir), "rev-parse", "--verify", "--quiet", "origin/development"],  # noqa: S607
        capture_output=True, check=False, timeout=FETCH_TIMEOUT,
    )  # fmt: skip
    return "origin/development" if done.returncode == 0 else "development"


def _fetch_once(gdir: Path, now: float) -> bool:
    """One ``git fetch origin development`` (short timeout), at most once per ``FETCH_PAUSE`` per goals directory."""
    stamp = gdir / ".fetch-stamp"
    try:
        if now - stamp.stat().st_mtime < FETCH_PAUSE:
            return False
    except OSError:
        pass
    ran = False
    try:
        done = subprocess.run(  # noqa: S603
            ["git", "--git-dir", str(gdir.parent), "fetch", "--quiet", "origin", "development"],  # noqa: S607
            capture_output=True, check=False, timeout=FETCH_TIMEOUT,
        )  # fmt: skip
        ran = done.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ran = False
    with contextlib.suppress(OSError):
        gdir.mkdir(parents=True, exist_ok=True)
        stamp.write_text(str(now), encoding="utf-8")  # a failed fetch is not repeated on the next Stop either
        os.utime(stamp, (now, now))
    return ran


def local_probes(gdir: Path, now: float | None = None, free: tuple[int, int] | None = None) -> Probes:
    """Local probes: no process start, no reservation. The only network access is the bounded ``_fetch_once``.

    ``reservable`` reads the allocation table (scope overlap with any other holder, goals included) and the measured
    free RAM and disk (``free`` overrides the measurement) minus what unstarted reservations already claim."""

    when = time.time() if now is None else now

    def reservable(item: dict) -> bool:
        table = goal._alloc(gdir)  # noqa: SLF001
        rid = f"{item.get('goal', '')}/{item['id']}"
        if any(r["id"] == rid for r in table["reservations"]):
            return True  # already holds it
        if any(goal.scopes_overlap(r["scope"], item.get("scope") or []) for r in table["reservations"]):
            return False
        need_ram, need_disk = int(item.get("ram_mb") or 0), int(item.get("disk_mb") or 0)
        if not (need_ram or need_disk):
            return True
        have = free if free is not None else goal.measure_free(gdir if gdir.is_dir() else gdir.parent)
        pending = [r for r in table["reservations"] if not r["materialized"]]
        return (
            have[0] - sum(r["ram_mb"] for r in pending) >= need_ram
            and have[1] - sum(r["disk_mb"] for r in pending) >= need_disk
        )

    refs: list[str] = []

    def evidence(crit: dict) -> bool:
        if not refs or refs[0] == "":
            refs[:] = [_dev_ref(gdir.parent)]
        return goal.evidence_valid(crit, dev=refs[0])

    def refresh() -> bool:
        ran = _fetch_once(gdir, when)
        refs.clear()  # the remote-tracking ref may have appeared or moved
        return ran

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

    return Probes(now=when, wait=wait, reservable=reservable, evidence_valid=evidence, refresh_remote=refresh)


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


def plan_path(root: Path, src: object) -> Path:
    """A recorded plan path; a relative one (older record) is relative to the checkout root, never the cwd."""
    path = Path(str(src))
    return (path if path.is_absolute() else root / path).resolve()


def _same_plan(root: Path, rec: dict, plan: Path) -> bool:
    src = rec.get("source_plan")
    return bool(src) and plan_path(root, src) == plan.resolve()


def _records(gdir: Path) -> list[dict]:
    """Every readable goal record in the goals directory (unreadable files and internal names are skipped)."""
    found: list[dict] = []
    for path in sorted(gdir.glob("*.json")) if gdir.is_dir() else []:
        try:
            found.append(goal.load(gdir, path.stem))
        except goal.GoalError:
            continue
    return found


def _from_plan(item: dict) -> bool:
    """Plan step: carries ``plan_key``. Older records (#1392) made ``s<N>`` ids, with or without ``plan_state``."""
    return "plan_key" in item or "plan_state" in item or re.fullmatch(r"s\d+", str(item["id"])) is not None


def _plan_keys(rec: dict | None) -> set[str]:
    """Plan-step keys of a record: what a ``[!]`` line's reason suffix is matched against."""
    return {i["plan_key"] for i in (rec or {}).get("items", []) if "plan_key" in i}


def _carry_unmet(item: dict, src: dict, replace: bool = False) -> None:
    """A dependency the plan names but nothing resolves stays as ``unmet_after`` (blocking, never dropped).

    A plan step is governed by the plan file (``replace``): fixing or removing the name there clears it, and a later
    merge of the unchanged plan puts back exactly what the plan names, nothing the Operator already resolved."""
    old = [] if replace else item.get("unmet_after", [])
    merged = [*dict.fromkeys([*old, *src.get("unmet_after", [])])]
    if merged:
        item["unmet_after"] = merged
    else:
        item.pop("unmet_after", None)


def _merge_plan(rec: dict, new: dict) -> list[str]:
    """Merge the plan's step states into the record. Steps are keyed by their text (``plan_key``), not by position.

    A new step is added; a step gone from the plan is dropped (items from the CLI never are). A changed checkbox or
    changed ``waiting:`` text updates the step and replaces its wait. Everything else stays: lease, wake-up, refusal,
    tests, acceptance, and the state and waits the CLI wrote. The Operator stop of ``stopped-plans.json`` is applied.
    A changed step text is a new step (the state and waits of the old text are dropped). ``after`` lists follow:
    a dependency on a step that is only re-keyed (same title, e.g. a legacy ``s<N>`` id) is remapped; a dependency on a
    step that is really gone is removed, so the dependent step becomes ready (more refusal, never an unknown id).
    Returns what was removed, for the log.
    """
    steps = [s for s in new["items"] if "plan_key" in s]  # specification items are merged by ``_merge_spec``
    keep = {s["id"] for s in steps}
    gone = {i["id"] for i in rec["items"] if _from_plan(i) and i["id"] not in keep}
    titles = {s["title"]: s["id"] for s in steps}
    remap = {i["id"]: [titles[i["title"]]] for i in rec["items"] if i["id"] in gone and i.get("title") in titles}
    for i in rec["items"]:  # a step that covered specification tasks hands its dependents over to those tasks
        if i["id"] in gone and i["id"] not in remap and i.get("covers"):
            remap[i["id"]] = list(i["covers"])
    rec["items"] = [i for i in rec["items"] if i["id"] not in gone]
    removed: list[str] = []
    for i in rec["items"]:
        after = [t for d in i.get("after", []) for t in remap.get(d, [d])]
        removed += [f"{i['id']} after {d}" for d in after if d in gone]
        i["after"] = [d for n, d in enumerate(after) if d not in gone and d != i["id"] and d not in after[:n]]
    rec["waits"] = [w for w in rec["waits"] if w.get("item") not in gone]
    have = {i["id"]: i for i in rec["items"]}
    wanted: list[tuple[dict, str]] = []
    for step in steps:
        item = have.get(step["id"])
        if item is None:
            rec["items"].append(dict(step))
            have[step["id"]] = rec["items"][-1]
            continue
        if step.get("explicit_id") and "plan_key" not in item and not _from_plan(item):
            wanted += [(item, dep) for dep in step["after"]]  # an exported CLI item: only its dependencies are merged
            _carry_unmet(item, step, replace=True)
            continue
        item["title"] = step["title"]
        if item.get("plan_state") != step["plan_state"] or item.get("plan_wait") != step["plan_wait"]:
            item["state"] = step["state"]
            if step.get("wait"):
                old = {step["wait"], item.get("wait")}  # a changed wait is a new wait: the old one goes
                rec["waits"] = [w for w in rec["waits"] if w["key"] not in old]
                item["wait"] = step["wait"]
        item.update(plan_state=step["plan_state"], plan_wait=step["plan_wait"])
        if step.get("covers"):
            item["covers"] = step["covers"]
        wanted += [(item, dep) for dep in step["after"]]
        _carry_unmet(item, step, replace=True)
    _merge_spec(rec, new)
    for spec_item in (s for s in new["items"] if s.get("spec_task")):  # what the plan added to a spec item
        if (item := have.get(spec_item["id"])) is not None:
            wanted += [(item, dep) for dep in spec_item.get("plan_after", [])]
            _carry_unmet(item, spec_item)
    goal.seal_deps(rec)  # an id the record lacks (drifted specification, other specification) never stays in ``after``
    for item, dep in wanted:  # a dependency the plan file names is added, never replaced; a cycle stays unmet
        if dep not in have:  # the plan names an item the record lacks (a drifted specification): unmet, re-derived
            item["unmet_after"] = [*dict.fromkeys([*item.get("unmet_after", []), dep])]
        elif dep not in item["after"]:
            item["after"].append(dep)
            if goal.check_deps(rec["items"]):
                item["after"].pop()
                item["unmet_after"] = [*dict.fromkeys([*item.get("unmet_after", []), dep])]
    keys = {w["key"] for w in rec["waits"]}
    rec["waits"] += [w for w in new["waits"] if w["key"] not in keys]
    if new["stopped"] and not rec["stopped"]:
        rec["stopped"], rec["stop"] = True, {"session": new["lease"]["owner"], "at": new["lease"]["heartbeat"]}
    if rec["status"] == "done" and any(i["state"] != "done" for i in rec["items"]):
        rec["status"] = "active"  # the plan was reopened
    return removed


def _merge_spec(rec: dict, new: dict) -> None:
    """Carry the specification scope of a re-imported plan into the record: additions only.

    The record's own pin stays. A scope the record has not got yet is adopted when the record has no pin at all or the
    pinned revision is unchanged; a changed revision or another specification path is surfaced in ``spec_drift``
    (closing is refused until ``igx_goal spec-sync``) and is never adopted silently. No item, criterion or
    dependency is removed.
    """
    old = {p["path"]: p for p in goal.spec_pins(rec)}
    fresh = goal.spec_pins(new)
    if (new.get("spec_drift") or {}).get("why") == "conflict" and not rec.get("spec_drift"):
        rec["spec_drift"] = new["spec_drift"]  # a specification the plan names but cannot be taken: never closable
    if not fresh:
        return
    for pin in fresh:
        have = old.get(pin["path"])
        if have is None and old:  # the plan names a specification the goal is not pinned to
            rec["spec_drift"] = {"why": "path", "path": pin["path"], "pinned": sorted(old), "current": pin["blob"]}
            continue
        stale = (new.get("spec_drift") or {}).get("path") == pin["path"]  # the plan was exported at another revision
        if have is not None and (stale or have["blob"] != pin["blob"]):
            continue  # nothing is adopted: the record's accepted pin stays, ``check_spec_drift`` reports the file
        if have is None:  # a record without a pin takes the whole scope, with the plan's drift: never closable unseen
            rec["spec_refs"].append(pin)
            if new.get("spec_drift") and not rec.get("spec_drift"):
                rec["spec_drift"] = new["spec_drift"]
        known_i, known_c = {i["id"] for i in rec["items"]}, {c["id"] for c in rec["acceptance"]}
        rec["items"] += [dict(i) for i in new["items"] if i.get("spec") == pin["path"] and i["id"] not in known_i]
        rec["acceptance"] += [
            dict(c) for c in new["acceptance"] if c["source"] == f"spec:{pin['path']}" and c["id"] not in known_c
        ]
    # A revision line in the plan never overrides the record's pin: an accepted revision (``spec-sync``) wins.


def _plan_record(root: Path, plan: Path, session: str, now: float) -> tuple[Path, dict]:
    """Record of the active plan: imported on first use, afterwards the plan file is merged into it, never a rebuild."""
    gdir = goal.goals_dir(cwd=root)
    prior = next((r for r in _records(gdir) if _same_plan(root, r, plan)), None)
    gid = prior["id"] if prior else "plan-" + hashlib.sha1(str(plan.resolve()).encode()).hexdigest()[:12]  # noqa: S324
    new = goal.import_plan(gid, plan, session, root, now, _plan_keys(prior))
    if prior is None:
        return gdir, new
    prior["source_plan"] = str(plan.resolve())  # an older relative path becomes absolute
    _log_removed(root, prior, now, _merge_plan(prior, new))
    goal.check_spec_drift(prior, root)
    lease = prior["lease"]
    if lease["owner"] != session:  # the plan pointer names this session as owner: a new epoch, the old owner fails
        lease = {
            **lease,
            "owner": session,
            "epoch": lease["epoch"] + 1,
            "sessions": [*lease.get("sessions", []), session],
        }
    prior["lease"] = {**lease, "heartbeat": now}
    return gdir, prior


def _log_removed(root: Path, rec: dict, now: float, removed: list[str]) -> None:
    if removed:
        _live_log(
            root,
            {"time": now, "goal": rec["id"], "reason": "dependency on a removed plan step dropped", "after": removed},
        )


def _refresh(root: Path, rec: dict, session: str, now: float) -> list[dict]:
    """Merge a plan-backed record from its own plan file; returns the plan steps set aside when that file is missing
    or unreadable (one bad plan file affects only its own goal).

    The reason is logged. The set-aside steps stay in the judged view as ``blocked`` copies: a dependency on one is
    not satisfied for the dependent item only (never a goal-wide contradiction), independent ready items are still
    enforced, and the caller puts the original steps back before saving.
    """
    src = rec.get("source_plan")
    if not src:
        goal.check_spec_drift(rec, root)  # a pinned specification that changed is surfaced for every goal, plan or not
        return []
    plan = plan_path(root, src)
    why = f"plan file missing: {plan}"
    if plan.is_file():
        try:
            new = goal.import_plan(rec["id"], plan, session, root, now, _plan_keys(rec))
        except Exception as exc:  # noqa: BLE001 - an undecodable or unreadable plan must not disable the other goals
            why = f"plan file unreadable: {plan}: {exc}"
        else:
            rec["source_plan"] = str(plan)  # an older relative path becomes absolute here
            _log_removed(root, rec, now, _merge_plan(rec, new))
            goal.check_spec_drift(rec, root)  # after the merge, as in ``_plan_record``: one order for both paths
            return []
    _live_log(root, {"time": now, "session": session, "goal": rec["id"], "reason": why})
    goal.check_spec_drift(rec, root)
    held = [i for i in rec["items"] if _from_plan(i)]
    rec["items"] = [i for i in rec["items"] if not _from_plan(i)] + [
        {**i, "state": "blocked", "held": True} for i in held
    ]
    return held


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
    text = (
        f"Ready plan step: {names}. Continue it, or another independent ready step. A step that waits on an executor, "
        "reviewer, CI or the Operator is `- [!] <step> - waiting: <who>`; a finished step is `- [x]`. "
        "Stop only with ESCALATION: <type>, or when nothing unblocked is left."
    )
    spec = [i for i in rec["items"] if i["id"] in decision.items[:3] and i.get("spec_task")]
    if spec:  # a specification task is not a plan line: `- [x]` does nothing for it
        lease = rec["lease"]
        cli = (
            f"python -m scripts.hooks.igx_goal {{verb}} {rec['id']} --session {lease['owner']} --epoch {lease['epoch']}"
        )
        crit = (spec[0].get("criteria") or [f"{spec[0]['id']}:acc"])[-1]
        text += (
            f" Specification task {spec[0]['id']} is not finished by `- [x]`: meet its criterion with "
            f"`{cli.format(verb='criterion')} --id {crit} --met <commit sha of the evidence>`, then run "
            f"`{cli.format(verb='item')} --id {spec[0]['id']} --state done`."
        )
    return text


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


_VERIFY_REASON = (
    "Every step of goal {goal} is done, but acceptance criteria are still open or their evidence is invalid: "
    "{ids}. Verify the open criteria (`igx_goal criterion`), then stop. Stop only with ESCALATION: <type> when a "
    "criterion cannot be met."
)


def _drift_reason(rec: dict) -> str:
    """Refusal text for a specification drift: every command in it succeeds when the owning session runs it as is."""
    drift = rec["spec_drift"]
    why, path = drift.get("why", ""), drift.get("path", "")
    lease = rec["lease"]
    cli = f"python -m scripts.hooks.igx_goal {{verb}} {rec['id']} --session {lease['owner']} --epoch {lease['epoch']}"
    sync = cli.format(verb="spec-sync")
    head = f"Every step of goal {rec['id']} is done, but its specification is not taken over ({why} {path}). "
    tail = " The goal cannot close before. Stop only with ESCALATION: <type> when the change cannot be accepted."
    if why == "conflict":
        body = (
            f"A task id of {path} is already owned by another specification ({drift.get('error', '')}). That is a fix "
            f"in the specification files (not a command). After it, run `{sync} --spec {path}`."
        )
    elif why == "path":
        body = f"The plan names {path}, which the goal is not pinned to. Review it, then run `{sync} --spec {path}`."
    elif why == "dependency":
        ids = drift.get("items", [])
        named = goal.plan_after_names(str(rec.get("source_plan", "")))  # what the plan file itself names
        in_plan: list[str] = []
        alone = None  # the first item whose unmet dependency exists in the record only
        for item in (i for i in rec["items"] if i["id"] in ids):
            for dep in item.get("unmet_after", []):
                if any(t == item.get("title") and dep in (n, goal.resolve_dep_name(rec, n)) for t, n in named):
                    in_plan.append(f'step "{item.get("title")}" waits on "{dep}"')
                elif alone is None:
                    alone = item
        parts = []
        if in_plan:  # the plan is the source: a CLI change would be undone by the next merge of the plan
            parts.append(
                f"The plan file {rec.get('source_plan')} names a dependency nothing resolves: "
                f"{'; '.join(in_plan[:3])}. "
                "Fix or remove that name in the step's `<!-- igx-after: ... -->` line of the plan file (the plan, not "
                "the record, is the source of this dependency)."
            )
        if alone is not None:
            keep = ",".join(alone["after"])
            parts.append(
                f"Item {alone['id']} waits on {', '.join(alone['unmet_after'])}, which the record does not have and "
                f"no plan line names. Run `{sync}` if the task is in the specification, or drop it explicitly with "
                f'`{cli.format(verb="item")} --id {alone["id"]} --after "{keep}"`.'
            )
        body = " ".join(parts) or f"A dependency is unresolved. Run `{sync}`."
    elif drift.get("current") == "missing":
        body = f"The file {path} is missing. Restore it (or fix the path), then run `{sync}`."
    else:
        body = f"{path} changed since it was pinned. Review it, then run `{sync}`."
    return head + body + tail


def _judge(rec: dict, gdir: Path, now: float, active: bool) -> tuple[str | None, bool]:
    """Decide one goal: (refusal text or None, goal closed). The record only ever refuses; it never grants."""
    if rec["stopped"]:
        return None, False  # the Operator stop is sticky: never refused, never cleared here
    probes = local_probes(gdir, now)
    dropped = goal.reclaim_held(gdir, now, rec, probes.pid_alive)  # crashed, finished, never-started, taken-over
    if dropped:
        rec["reclaimed"] = {"at": now, "dropped": dropped}
    decision = reconcile(rec, probes, active)
    apply_actions(rec, decision.actions, gdir)
    text: str | None = None
    if decision.refuse:
        text = _block_reason(rec, decision)
    elif _needs_wakeup(rec, decision, active):
        text = _WAKE_REASON.format(goal=rec["id"], interval=int(WAKE_INTERVAL // 60))
    elif (
        decision.outcome == "verify-goal"
        and decision.derive
        and not active
        and (rec.get("refusal") or {}).get("digest") != decision.digest
    ):
        text = (
            _drift_reason(rec)
            if rec.get("spec_drift")
            else _VERIFY_REASON.format(goal=rec["id"], ids=", ".join(decision.derive[:5]))
        )
    if text:
        # the state AFTER the actions: our own requeue of a dead producer must not count as progress of the next stop
        rec["refusal"] = {"digest": progress(rec) if decision.actions else decision.digest}
    closed = decision.outcome == "close" or (
        decision.outcome == "verify-goal"
        and not rec.get("spec_drift")
        and not rec["acceptance"]
        and bool(rec.get("source_plan"))
        and bool(rec["items"])
    )
    if closed:
        rec["status"] = "done"
    why = "" if text or closed else _recovery(rec, decision)
    prior = rec.get("recovery") or {}
    rec["recovery"] = (  # explicit and durable: the Stop is allowed, the goal is neither closed nor done
        {"reason": why, "at": prior["at"] if prior.get("reason") == why else now, "digest": decision.digest}
        if why
        else None
    )
    rec["lease"]["heartbeat"] = now
    return text, closed


def _recovery(rec: dict, decision: Decision) -> str:
    """Why an allowed Stop leaves an active goal that still needs work: ready work past the refusal bound, ready work
    that waits for resources, or a CI / merge wait that nothing will wake. ``""`` when the goal is not stranded."""
    if decision.outcome == "continue" and not decision.refuse:
        return "ready work left after the refusal bound: " + ", ".join((decision.items or decision.derive)[:5])
    wake = rec["lease"].get("wakeup")
    if decision.outcome == "wait" and decision.waits == ["resources"] and (not wake or wake.get("id") == "none"):
        return "ready work waits for resources and no wake-up runs it"
    if decision.outcome in ("wait", "escalate"):
        waits = {w["key"]: w for w in rec["waits"]}
        pending = [
            w["key"]
            for i in rec["items"]
            if i["state"] == "waiting"
            and (w := waits.get(i.get("wait") or ""))
            and w["kind"] in ("pr-merged", "checks")
            if w.get("state") != "satisfied" and not w.get("producer")
        ]
        if pending and (not wake or wake.get("id") == "none"):
            return f"waiting on {', '.join(pending[:3])} and no scheduler wake-up is recorded"
    return ""


def _pointer_plan(root: Path) -> Path | None:
    pointer = root / ".tmp/session/autonomy/active-plan"
    try:
        lines = pointer.read_text(encoding="utf-8").strip().splitlines()
    except OSError:
        return None
    if not lines or not lines[0].strip():
        return None
    plan = Path(lines[0].strip())
    plan = plan if plan.is_absolute() else root / plan
    return plan if plan.is_file() else None


def _start_root(event: dict) -> Path | None:
    start = Path(str(event.get("cwd") or Path.cwd())).resolve()
    found = _find_root(start) or _git_root(start)
    env = os.environ.get("CLAUDE_PROJECT_DIR")
    return found or (Path(env) if env else None)


def live_stop(event: dict) -> dict | None:  # noqa: C901
    """Stop decision in mode ``on``: ``None`` allows; a ``{"decision": "block", ...}`` dict refuses this stop.

    Every not-done goal record owned by this session is reconciled, whoever created it (``igx_goal open``,
    ``import-plan`` or first use of the active-plan pointer). The plan file is merged into its record, never a rebuild.
    No pointer and no owned record: allow. A stopped goal, a non-owner, ``error`` / ``aborted`` and
    ``stop_hook_active`` are never refused. The record grants nothing: it can only refuse.
    """
    root = _start_root(event)
    if root is None:
        return None
    session = str(event.get("session_id") or "")
    if str(event.get("status") or "").strip().lower() in ("error", "aborted"):
        _live_log(
            root, {"time": time.time(), "session": session, "new": "allow", "reason": "allow: status error or aborted"}
        )
        return None
    active = bool(event.get("stop_hook_active"))
    now = time.time()
    gdir = goal.goals_dir(cwd=root)
    plan = _pointer_plan(root)
    owns_plan = plan is not None and not _not_this_stop(root, event, session)
    pointer_id = ""
    messages: list[str] = []
    closed_plans: list[Path] = []
    with goal.locked(gdir):
        recs = {r["id"]: r for r in _records(gdir) if r.get("status") != "done" and r["lease"].get("owner") == session}
        if owns_plan and plan is not None:
            try:
                _, prec = _plan_record(root, plan, session, now)
            except Exception as exc:  # noqa: BLE001 - one bad plan file affects only its own goal
                _live_log(root, {"time": now, "session": session, "reason": f"plan file unreadable: {plan}: {exc}"})
            else:
                recs[prec["id"]] = prec
                pointer_id = prec["id"]
        for rec in recs.values():
            held = [] if rec["id"] == pointer_id else _refresh(root, rec, session, now)  # each from its own plan file
            ids = {h["id"] for h in held}
            if rec.get("status") == "done" or (held and all(i["id"] in ids for i in rec["items"])):
                continue
            text, closed = _judge(rec, gdir, now, active)
            if held:  # the plan file is missing: its steps are neither judged nor closed over
                rec["items"] = [i for i in rec["items"] if i["id"] not in ids] + held
                if closed:
                    rec["status"], closed = "active", False
            goal.save(gdir, rec)
            line = {"time": now, "session": session, "goal": rec["id"], "new": "block" if text else "allow",
                    "stopped": rec["stopped"], "closed": closed}  # fmt: skip
            if rec.get("recovery"):
                line["recovery"] = rec["recovery"]["reason"]
            if (rec.get("reclaimed") or {}).get("at") == now:
                line["reclaimed"] = rec["reclaimed"]["dropped"]
            _live_log(root, line)
            if text:
                messages.append(f"[goal {rec['id']}] {text}")
            if closed and rec.get("source_plan"):
                closed_plans.append(Path(str(rec["source_plan"])))
    if plan is not None and any(p.resolve() == plan.resolve() for p in closed_plans):
        for rel in (Path(".tmp/session/autonomy/active-plan"), Path(".tmp/session/autonomy/stop-state.json")):
            (root / rel).unlink(missing_ok=True)  # every step of the plan is done: pointer and stop state cleared
    if not messages:
        return None
    return {"decision": "block", "reason": messages[0] if len(messages) == 1 else " | ".join(messages)}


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
    root = _start_root(payload)
    if root is None:
        return ""
    session = str(payload.get("session_id") or "")
    plan = _pointer_plan(root)
    if plan is not None:
        _, rec = _plan_record(root, plan, session, time.time())  # read only: nothing is saved
        specs = goal.plan_specs(plan.read_text(encoding="utf-8", errors="replace").splitlines())  # one rule, as import
        tail = f"plan: {plan}" + (f"; specification: {', '.join(p for p, _ in specs)}" if specs else "")
    else:
        records = [r for r in _records(goal.goals_dir(cwd=root)) if r.get("status") != "done"]
        owned = [r for r in records if r["lease"]["owner"] == session]
        # a goal another (finished) session left stranded is shown to the next session: it is recoverable
        owned = owned or [r for r in records if r.get("recovery") and not r["stopped"]]
        if not owned:
            return ""
        rec, tail = owned[0], ""
    lines = [*digest(rec)[:7], *([tail] if tail else [])]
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
    if (
        goal.mode() != "off"
    ):  # the goal digest belongs to the goal code; the epoch reset and task line run in every mode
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


_VERDICT = re.compile(r"^\s*(DONE|BLOCKED)\b", re.MULTILINE)


def settle_agent(payload: dict) -> list[str]:
    """SubagentStop: settle the running item whose producer is the finished sub-agent (the hand-back).

    ``DONE:`` in the sub-agent's last message makes the item ``done``, ``BLOCKED:`` makes it ``blocked``, anything else
    (no hand-back: the agent died or was cut off) ``failed`` with attempts + 1, retried by the usual bound. The
    producer is removed and the item's reservation released. An item registered with the agent id ``pending`` is
    matched when no item names this agent. Returns the settled ``goal/item`` ids; touches only goals of this session.
    """
    agent, session = str(payload.get("agent_id") or ""), str(payload.get("session_id") or "")
    root = _start_root(payload) if agent and session and goal.mode() != "off" else None
    if root is None:
        return []
    gdir, now = goal.goals_dir(cwd=root), time.time()
    verdicts = _VERDICT.findall(str(payload.get("last_assistant_message") or ""))
    settled: list[str] = []
    with goal.locked(gdir):
        found = []
        for rec in _records(gdir):
            if rec.get("status") == "done" or rec["lease"]["owner"] != session:
                continue
            for i in rec["items"]:
                if i["state"] == "running" and "agent" in (i.get("producer") or {}):
                    found.append((rec, i))
        named = [(r, i) for r, i in found if i["producer"]["agent"] == agent]
        pending = [(r, i) for r, i in found if i["producer"]["agent"] == "pending"]
        for rec, item in named or pending[:1]:
            item.pop("producer", None)
            word = verdicts[-1] if verdicts else ""
            if word == "DONE":
                item["state"] = "done"
            elif word == "BLOCKED":
                item["state"] = "blocked"
            else:
                item["state"], item["attempts"] = "failed", item.get("attempts", 0) + 1
            goal.release_held(gdir, f"{rec['id']}/{item['id']}")
            rec["lease"]["heartbeat"] = now
            goal.save(gdir, rec)
            settled.append(f"{rec['id']}/{item['id']}")
            _live_log(root, {"time": now, "session": session, "goal": rec["id"], "item": item["id"], "agent": agent,
                             "settled": item["state"]})  # fmt: skip
    return settled


def main(argv: list[str]) -> int:
    """Hook entry: ``session-start`` (SessionStart) and ``subagent-stop`` (SubagentStop); both fail open."""
    if os.environ.get("IGX_HOOKS", "").strip().lower() == "off":  # the sweep and the epoch reset run in every goal mode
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
            with contextlib.suppress(Exception):  # settling is an extra: the worktree sweep must still run
                settle_agent(payload)
            sweep(payload)
    except Exception:  # noqa: BLE001, S110 - a hook must never fail the session
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
