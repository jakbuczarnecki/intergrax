"""Campaign lifecycle and executor activity, derived from existing sources (no second orchestration engine).

A Goal Record says what was *recorded* (``running``, a producer deadline); only a transcript that is being
written says an executor is *observed* working. The observer emits one ``lifecycle-state`` event per goal
whenever the derived state changes, and the report integrates those segments.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# an executor counts as observed while its transcript was written at most this long ago
ACTIVITY_WINDOW_S = 300.0
EXECUTOR_AGENT = "igx-implementer"

AWAITING = "awaiting-start"
INITIALIZATION = "initialization"
RECOVERY = "recovery"
EXECUTING = "executing"
WAITING = "waiting"  # resources or events
WAITING_OPERATOR = "waiting-operator"
UNCONFIRMED = "unconfirmed"  # recorded as open or running, nothing observed and no live wait
STOPPED = "stopped"
FINISHED = "finished"

PHASES = (AWAITING, INITIALIZATION, RECOVERY, EXECUTING, WAITING, WAITING_OPERATOR, UNCONFIRMED, STOPPED, FINISHED)
AUTONOMOUS_PHASES = (EXECUTING, WAITING)
FINISHED_STATUSES = ("done", "closed", "cancelled", "abandoned")
DEAD_REASONS = ("dead-producer", "executor vanished", "dead-executor")


def last_writes(files: Iterable[tuple[Path, str, str | None]], keys: set[str]) -> dict[str, float]:
    """Newest transcript write per wanted session / agent id."""
    out: dict[str, float] = {}
    for path, key, _parent in files:
        if key not in keys:
            continue
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        out[key] = max(mtime, out.get(key, 0.0))
    return out


def running_at(snap: dict, running: Iterable, done: Iterable) -> bool:
    """Was the campaign already under way in this record: open, not stopped, with running or finished work."""
    if snap.get("stopped") or str(snap.get("status") or "") in FINISHED_STATUSES:
        return False
    return bool(running) or bool(done)


def _transcript_key(state: dict, executor: str) -> str:
    """A desktop-session executor (``local_...``) writes its transcript under its CLI session id."""
    row = (state.get("registry") or {}).get(executor)
    return str((row or {}).get("cli") or executor)


def spawn_items(ctx: Any, history: Iterable[dict] = ()) -> dict[str, str]:
    """``tool_use -> item`` of every executor spawn; ``history`` seeds the state of an older observer."""
    spawns = ctx.state.setdefault("spawn_items", {})
    for e in (*history, *ctx.events):
        if e["type"] == "executor-spawned" and e.get("item"):
            spawns[str((e.get("data") or {}).get("tool_use"))] = e["item"]
    return spawns


def _spawned(ctx: Any, snap: dict) -> dict[str, str]:
    """``agent id -> item`` of the implementer sub-agents of this goal's orchestrator.

    A record may hold an agent type or a previous attempt as ``executor``; the spawn call is what ties a
    transcript to an item.
    """
    items = snap.get("items") or {}
    owner = _transcript_key(ctx.state, str(snap.get("owner") or ""))
    spawns = ctx.state.get("spawn_items") or {}
    out: dict[str, str] = {}
    for key, s in (ctx.state.get("sessions") or {}).items():
        if not owner or s.get("parent") != owner or s.get("agent_type") != EXECUTOR_AGENT:
            continue
        text = str(s.get("desc") or "")
        spawned = str(spawns.get(str(s.get("tool_use"))) or s.get("item") or "")
        mentions = {i: re.search(rf"(?<![\w-]){re.escape(i)}(?![\w-])", text) for i in items}
        named = sorted((m.start(), i) for i, m in mentions.items() if m)
        item = spawned
        if named and all(i != spawned for _, i in named):  # else the spawn call decides between several
            item = named[0][1]
        # "ECS-S5-34-SKILL" is often ordered as "ECS-S5-34, SKILL part": the description has the suffix
        for sibling in items:
            suffix = sibling[len(item) + 1 :] if sibling.startswith(f"{item}-") else ""
            if suffix and re.search(rf"\b{re.escape(suffix)}\b", text):
                item = sibling
                break
        if item in items:
            out[key] = item
    return out


def observe(ctx: Any, files: list, since: float, history: Iterable[dict] = ()) -> None:
    """Emit ``lifecycle-state`` for every monitored goal whose derived state changed since the last pass."""
    state = ctx.state
    spawn_items(ctx, history)
    goals = state.get("goals") or {}
    if not goals:
        return
    wanted: set[str] = set()
    for g in goals.values():
        snap = g.get("snap") or {}
        wanted.add(_transcript_key(state, str(snap.get("owner") or "")))
        for it in (snap.get("items") or {}).values():
            if it.get("state") == "running" and it.get("executor"):
                wanted.add(_transcript_key(state, str(it["executor"])))
        wanted.update(_spawned(ctx, snap))
    written = last_writes(files, wanted - {""})
    now = ctx.now()
    floor = max(now - ACTIVITY_WINDOW_S, since)  # activity before the experiment is never evidence
    for gid, g in goals.items():
        snap = g.get("snap")
        if snap:
            _observe_goal(ctx, gid, g, snap, written, floor, now)


def _observe_goal(ctx: Any, gid: str, g: dict, snap: dict, written: dict, floor: float, now: float) -> None:
    state = ctx.state
    running = [(iid, it) for iid, it in (snap.get("items") or {}).items() if it.get("state") == "running"]
    active: dict[str, str] = {}  # item -> newest written implementer transcript
    for key, iid in sorted(_spawned(ctx, snap).items(), key=lambda kv: written.get(kv[0], 0.0)):
        if written.get(key, 0.0) >= floor:
            active[iid] = key
    items = snap.get("items") or {}
    executors = []
    for iid, it in running:
        ex = str(it.get("executor") or "")
        if iid in active:
            ex, seen = active[iid], True
        else:
            seen = bool(ex) and written.get(_transcript_key(state, ex), 0.0) >= floor
        executors.append({"item": iid, "executor": ex, "status": "confirmed" if seen else "unconfirmed"})
    for iid, key in sorted(active.items()):  # working, although the record does not say "running" (yet)
        state_of = str((items.get(iid) or {}).get("state") or "")
        if state_of not in ("running", "done"):
            executors.append({"item": iid, "executor": key, "status": "confirmed", "recorded": state_of})
    confirmed = sum(1 for e in executors if e["status"] == "confirmed")
    unconfirmed = len(executors) - confirmed
    orchestrator = written.get(_transcript_key(state, str(snap.get("owner") or "")), 0.0) >= floor

    done = [iid for iid, it in (snap.get("items") or {}).items() if it.get("state") == "done"]
    lc = state.setdefault("lifecycle", {}).get(gid)
    if lc is None:
        lc = state["lifecycle"][gid] = {
            "base_sig": g.get("sig"),
            "base_stopped": bool(snap.get("stopped")),
            "base_running": sorted(iid for iid, _ in running),
            "base_live": running_at(snap, running, done),  # joined mid-campaign: never "awaiting-start"
            "started": running_at(snap, running, done),
            "autonomous": False,
            "last": None,
        }
    status = str(snap.get("status") or "")
    stopped = bool(snap.get("stopped"))
    if not stopped and (lc["base_stopped"] or confirmed or orchestrator or g.get("sig") != lc["base_sig"]):
        lc["started"] = True
    if not stopped and (confirmed or (lc.get("base_live") and orchestrator)):
        lc["autonomous"] = True
    operator_wait = any(
        w.get("state") == "live" and w.get("kind") == "operator" for w in (snap.get("waits") or {}).values()
    )
    live_wait = any(w.get("state") == "live" for w in (snap.get("waits") or {}).values())
    dead = any(str(it.get("reason") or "").startswith(DEAD_REASONS) for _, it in running)

    if status in FINISHED_STATUSES:
        phase = FINISHED
    elif stopped:
        phase = STOPPED if lc["started"] else AWAITING
    elif not lc["started"]:
        phase = AWAITING
    elif confirmed:
        phase = EXECUTING
    elif operator_wait and not running:
        phase = WAITING_OPERATOR
    elif not lc["autonomous"] and lc.get("base_live"):
        phase = RECOVERY if dead else UNCONFIRMED
    elif not lc["autonomous"]:
        phase = RECOVERY if lc["base_running"] else INITIALIZATION
    elif unconfirmed:
        phase = RECOVERY if dead else UNCONFIRMED
    elif orchestrator or live_wait:
        phase = WAITING
    else:
        phase = UNCONFIRMED  # open campaign, but nobody and nothing it waits for is evidenced

    recorded = sum("recorded" not in e for e in executors)
    row = [phase, confirmed, unconfirmed, snap.get("capacity"), recorded]
    if lc["last"] == row:
        return
    lc["last"] = row
    lc["seq"] = lc.get("seq", 0) + 1  # two changes may read the same time; neither may be dropped
    ctx.ev(
        key=f"lifecycle|{gid}|{now:.3f}|{lc['seq']}",
        type="lifecycle-state",
        source="observer",
        ts=now,
        goal=gid,
        after={"phase": phase, "confirmed": confirmed, "unconfirmed": unconfirmed, "capacity": snap.get("capacity")},
        data={"executors": executors[:40], "orchestrator_active": orchestrator},
        confidence="inferred",
    )


# =========================================================================== report side


def segments(events: list[dict], goal: str, end: float) -> list[dict]:
    """Lifecycle segments of one goal. Time while no observer ran belongs to no segment.

    An observer that crashed, rebooted or slept leaves no ``observer-stop``: the ``observer-start`` /
    ``observer-gap`` that follows carries ``last_pass``, the last time anything was actually observed.
    """
    out: list[dict] = []
    open_row: dict | None = None
    # a downtime marker and the state of the same pass can share one clock tick: the marker always comes first
    rank = {"observer-start": 0, "observer-gap": 0, "lifecycle-state": 1}
    for e in sorted(events, key=lambda e: (e["t"], rank.get(e["type"], 2))):
        if e["type"] == "lifecycle-state" and e.get("goal") == goal:
            if open_row:
                out.append({**open_row, "end": e["t"]})
            open_row = {"start": e["t"], **(e.get("after") or {}), "executors": (e.get("data") or {}).get("executors")}
        elif e["type"] == "observer-stop" and open_row:
            out.append({**open_row, "end": e["t"]})
            open_row = None
        elif e["type"] in ("observer-start", "observer-gap") and open_row:
            seen = float((e.get("data") or {}).get("last_pass") or open_row["start"])
            out.append({**open_row, "end": min(e["t"], max(open_row["start"], seen))})
            open_row = None
    if open_row:
        out.append({**open_row, "end": max(open_row["start"], end)})
    return out


def phase_seconds(segs: list[dict]) -> dict[str, float]:
    out = dict.fromkeys(PHASES, 0.0)
    for s in segs:
        out[s["phase"]] = out.get(s["phase"], 0.0) + max(0.0, s["end"] - s["start"])
    return {k: round(v, 1) for k, v in out.items()}


def utilization(segs: list[dict]) -> dict:
    """Confirmed executors over capacity, only for intervals where every recorded executor was observed."""
    used = total = unknown = 0.0
    peak = 0
    for s in segs:
        dt = max(0.0, s["end"] - s["start"])
        if s["phase"] in (AWAITING, STOPPED, FINISHED):
            continue
        cap = s.get("capacity")
        if s["phase"] == UNCONFIRMED or s.get("unconfirmed") or not cap:
            unknown += dt
            continue
        peak = max(peak, s.get("confirmed") or 0)
        used += dt * min(1.0, (s.get("confirmed") or 0) / cap)
        total += dt
    return {
        "value": round(used / total, 3) if total else None,
        "observed_s": round(total, 1),
        "unconfirmed_s": round(unknown, 1),
        "max_active": peak,
    }


def idle_with_ready(segs: list[dict], series: list[dict], end: float) -> float | None:
    """Seconds with a ready item and a free slot recorded while the running campaign had nobody observed."""
    if not segs or not series:
        return None
    total = 0.0
    for i, r in enumerate(series):
        stop = series[i + 1]["t"] if i + 1 < len(series) else end
        if not (isinstance(r.get("free"), int) and r["free"] > 0 and r["ready"] > 0):
            continue
        for s in segs:
            if (
                s["phase"] in (WAITING, INITIALIZATION, RECOVERY)
                and not s.get("confirmed")
                and not s.get("unconfirmed")
            ):
                total += max(0.0, min(stop, s["end"]) - max(r["t"], s["start"]))
    return round(total, 1)


def active_start(segs: list[dict]) -> float | None:
    """First moment the campaign did anything in this experiment."""
    return next((s["start"] for s in segs if s["phase"] not in (AWAITING, STOPPED, FINISHED)), None)


# --------------------------------------------------------------------------- operator input and delivered work

INITIAL_ORDER = "initial-order"
INITIAL_RESUME = "initial-resume"
INFORMATIONAL = "informational"
REQUIRED = "required"


def classify_interventions(events: list[dict], autonomy_at: float | None, fresh_start: bool) -> dict[str, str]:
    """``event id -> category``. Only ``required`` input speaks against autonomy.

    ``fresh_start``: the campaign was not running when the experiment began, so the first order and the first
    formal resume given before autonomous work started are its initialization.
    """
    out: dict[str, str] = {}
    launched = resumed = False
    for e in events:
        before = autonomy_at is None or e["t"] <= autonomy_at
        resume = e["type"] == "operator-resume" or (
            e["type"] == "goal-command" and str(e.get("after") or "").startswith("resume")
        )
        if resume and fresh_start and before and not resumed:
            out[e["id"]], resumed = INITIAL_RESUME, True
        elif e["type"] == "operator-message" and str(e.get("reason") or "").rstrip().endswith("?"):
            out[e["id"]] = INFORMATIONAL
        elif e["type"] in ("operator-message", "operator-command") and fresh_start and before and not launched:
            out[e["id"]], launched = INITIAL_ORDER, True
        else:
            out[e["id"]] = REQUIRED
    return out


def delivery_provenance(events: list[dict], baseline: dict, item_prs: dict, segs: list[dict], start: float) -> dict:
    """Where every item finished inside the window came from. Unprovable origin stays ``undetermined``."""
    merged_at = {str(e.get("pr")): e["t"] for e in events if e["type"] == "pr-merged"}
    base_running = set(baseline.get("running") or {})
    base_done = set(baseline.get("done") or [])
    started: set[str] = set()
    prs = dict(item_prs)
    out: dict[str, list] = {"recovered": [], "new_work": [], "undetermined": []}
    accepted: list[dict] = []
    for e in events:
        if e["t"] < start or not e.get("item"):
            continue
        if e["type"] == "executor-spawned" or (e["type"] == "item-state-change" and e.get("after") == "running"):
            started.add(e["item"])
        if e["type"] != "item-state-change" or e.get("after") != "done" or e["item"] in base_done:
            continue
        item = e["item"]
        merged = merged_at.get(str(e.get("pr") or prs.get(item) or ""))
        phase = next((s["phase"] for s in segs if s["start"] <= e["t"] <= s["end"]), "")
        if merged is not None and merged < start:
            kind = "recovered"  # published before the experiment, only reconciled now
        elif item in base_running:
            kind = "recovered" if merged is None else "undetermined"
        elif item in started and merged is not None:
            kind = "new_work"
        elif item not in started and phase in (INITIALIZATION, RECOVERY):
            kind = "recovered"
        else:
            kind = "undetermined"
        accepted.append(e)
        out[kind].append(item)
    return {
        "done_before_experiment": len(base_done) if "done" in baseline else (baseline.get("items") or {}).get("done"),
        "accepted_during_experiment": [e["item"] for e in accepted],
        **out,
        "events": [e for e in accepted if e["item"] in set(out["new_work"])],
    }
