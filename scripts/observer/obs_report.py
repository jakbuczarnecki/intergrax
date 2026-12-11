"""AUTONOMY OBSERVER - deterministic reports and metrics (no LLM).

Every metric is computed from the experiment's own files (events, manual marks, tokens, snapshots, state);
nothing here reads a monitored source. Each metric carries ``unit``, ``value`` and ``basis`` (fact /
inferred / unavailable) so missing telemetry is never reported as zero.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import Counter, defaultdict
from typing import Any

from scripts.observer import obs_lifecycle
from scripts.observer.obs_store import Experiment, iter_jsonl, utc_iso

ESCALATED_TYPES = {
    "escalation",
    "operator-wait-opened",
    "approval-request",
    "question-to-operator",
    "manual-merge-request",
    "awaiting-operator",
}
INCIDENT_OPEN_PHASES = {"detected", "blocked", "escalated"}
# token cost weights, identical to scripts/governance/token_usage.py
W_IN, W_CR, W_CW, W_OUT = 1.0, 0.1, 1.25, 5.0


# =========================================================================== helpers


def _m(value: Any, unit: str, basis: str, definition: str, **extra: Any) -> dict:
    return {"value": value, "unit": unit, "basis": basis, "definition": definition, **extra}


def _unavailable(unit: str, definition: str, why: str) -> dict:
    return _m(None, unit, "unavailable", definition, missing=why)


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    i = min(len(s) - 1, max(0, round(q * (len(s) - 1))))
    return round(s[i], 1)


def _dist(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "median_s": round(statistics.median(values), 1),
        "p90_s": _pct(values, 0.9),
        "max_s": round(max(values), 1),
        "mean_s": round(statistics.fmean(values), 1),
    }


def is_intervention(ev: dict) -> bool:
    return ev.get("operator") == "confirmed" and ev.get("phase") == "intervention"


# A manual mark this close to an automatically recorded intervention of the same goal (or a mark of the same
# kind) is the same act recorded twice: it is kept in the timeline with phase "duplicate" and not counted.
MARK_DEDUP_WINDOW_S = 600.0


# =========================================================================== goal attribution


class View:
    """Experiment data indexed per goal (events attributed directly or through session links)."""

    def __init__(self, exp: Experiment) -> None:
        self.exp = exp
        self.meta = exp.meta
        self.state = exp.load_state()
        self.events = exp.events()
        self.links: dict[str, list[str]] = self.state.get("links") or {}
        self.sessions: dict[str, dict] = self.state.get("sessions") or {}
        self.snapshots = list(iter_jsonl(exp.snapshots_path))
        self.classes = {c["event"]: c for c in exp.classifications() if c.get("event")}
        # item -> PR per goal (from the last observed Goal Record snapshot)
        self.item_pr: dict[str, dict[str, str]] = {}
        for gid, g in (self.state.get("goals") or {}).items():
            items = (g.get("snap") or {}).get("items") or {}
            self.item_pr[gid] = {iid: it["pr"] for iid, it in items.items() if it.get("pr")}
        self.events = self._dedup_marks(self.events)

    def _dedup_marks(self, events: list[dict]) -> list[dict]:
        """Mark manual interventions that repeat an automatically recorded one (or an earlier mark)."""
        auto = [e for e in events if is_intervention(e) and e.get("source") != "manual-mark"]
        kept: list[dict] = []
        out: list[dict] = []
        for ev in events:
            if ev.get("source") != "manual-mark" or not is_intervention(ev):
                out.append(ev)
                continue
            if (ev.get("data") or {}).get("distinct"):  # never a duplicate itself, but a later repeat of it is
                kept.append(ev)
                out.append(ev)
                continue
            dup = next((c for c in auto if self._same_act(ev, c, same_kind=False)), None) or next(
                (c for c in kept if self._same_act(ev, c, same_kind=True)), None
            )
            if dup is None:
                kept.append(ev)
                out.append(ev)
            else:
                out.append({**ev, "phase": "duplicate", "dup_of": dup["id"]})
        return out

    def _same_act(self, mark: dict, other: dict, *, same_kind: bool) -> bool:
        if abs(float(other.get("t") or 0) - float(mark.get("t") or 0)) > MARK_DEDUP_WINDOW_S:
            return False
        if same_kind and other["type"] != mark["type"]:
            return False
        for key in ("pr", "item", "session"):
            if mark.get(key) and other.get(key) and mark[key] != other[key]:
                return False
        if same_kind and (mark.get("item") or "") != (other.get("item") or ""):
            return False
        if mark.get("pr") and mark.get("pr") == other.get("pr"):
            return True
        if mark.get("session") and mark.get("session") == other.get("session"):
            return True
        return bool(set(self.goals_of(mark)) & set(self.goals_of(other)))

    def goals(self) -> list[str]:
        return list(self.meta.get("goals") or sorted(self.state.get("goals") or {}))

    def goals_of(self, ev: dict) -> list[str]:
        if ev.get("goal"):
            return [ev["goal"]]
        s = ev.get("session") or ""
        out = list(self.links.get(s, []))
        parent = (self.sessions.get(s) or {}).get("parent")
        if parent:
            out += [g for g in self.links.get(parent, []) if g not in out]
        if not out and ev.get("pr"):
            out = [g for g, m in self.item_pr.items() if ev["pr"] in m.values()]
        return out

    def for_goal(self, goal: str) -> list[dict]:
        return [e for e in self.events if goal in self.goals_of(e)]

    def lifecycle_end(self, end: float) -> float:
        """A phase is known only up to the last observer pass, not to "now" of a dead observer."""
        seen = self.state.get("tick_at")
        return min(end, float(seen) + float(self.meta.get("interval") or 15)) if seen else end

    def window(self, evs: list[dict]) -> tuple[float, float]:
        start = float(self.meta.get("created_t") or 0) if self.meta.get("mode") == "live" else 0.0
        ts = [e["t"] for e in evs if e.get("t")]
        if not start:
            start = min(ts) if ts else time.time()
        end_cands = [*ts, *(s.get("t", 0) for s in self.snapshots)]
        end = max(end_cands) if end_cands else start
        if self.exp.pid_path.exists():
            end = max(end, time.time())
        return start, max(end, start)


# =========================================================================== incidents


def goal_recovered(ev: dict) -> bool:
    """Goal-level recovery: dispatch resumes, goal un-stopped, operator wait satisfied."""
    after = ev.get("after")
    return bool(
        (
            ev["type"] == "schedule"
            and isinstance(after, dict)
            and (after.get("dispatch") or [])
            and after.get("outcome") != "escalate"
        )
        or (ev["type"] == "goal-status-change" and not (after or {}).get("stopped"))
        or (ev["type"] == "operator-wait-state-change" and after == "satisfied")
    )


def build_incidents(evs: list[dict]) -> list[dict]:
    """Chains detected/blocked/escalated -> intervention -> unblocked -> recovered, per item (or goal)."""
    open_: dict[str, dict] = {}
    done: list[dict] = []
    goal_level: list[str] = []

    def close(key: str, ts: float, how: str, ev: dict) -> None:
        inc = open_.pop(key)
        inc["phases"].setdefault("unblocked" if how == "unblocked" else "recovered", ev["ts"])
        inc["closed_t"] = ts
        inc["closed_by"] = ev["type"]
        inc["autonomous"] = not inc["interventions"]
        if how != "unblocked":
            inc["phases"]["recovered"] = ev["ts"]
        done.append(inc)

    for ev in evs:
        t = ev.get("t") or 0
        ph = ev.get("phase")
        item = ev.get("item") or ""
        key = item or f"goal:{ev.get('goal') or '?'}"
        if ph in INCIDENT_OPEN_PHASES:
            inc = open_.get(key)
            if inc is None:
                inc = open_[key] = {
                    "key": key,
                    "item": item,
                    "opened_t": t,
                    "opened": ev["ts"],
                    "first": ev["type"],
                    "reason": ev.get("reason") or "",
                    "phases": {},
                    "interventions": [],
                    "events": [],
                }
                if not item:
                    goal_level.append(key)
            inc["phases"].setdefault(ph, ev["ts"])
            inc["events"].append(ev["id"])
            continue
        if is_intervention(ev):
            targets = [key] if item and key in open_ else list(open_)
            for k in targets:
                open_[k]["interventions"].append({"id": ev["id"], "ts": ev["ts"], "type": ev["type"]})
                open_[k]["phases"].setdefault("intervention", ev["ts"])
            continue
        if item and item in open_:
            if ph == "unblocked":
                open_[item]["phases"].setdefault("unblocked", ev["ts"])
                open_[item]["unblocked_t"] = t
            elif ph == "delivered" or ev["type"] == "pr-merged":
                close(item, t, "recovered", ev)
            continue
        # goal-level recovery: dispatch resumes, goal un-stopped, operator wait satisfied
        if goal_recovered(ev):
            for k in [k for k in open_ if k.startswith("goal:")]:
                close(k, t, "recovered", ev)
            for k, inc in list(open_.items()):  # item incidents whose item is unblocked already
                if inc.get("unblocked_t") and ev["type"] == "schedule":
                    close(k, t, "recovered", ev)
    for inc in open_.values():
        inc["closed_t"] = None
        inc["autonomous"] = None
        done.append(inc)
    return done


def link_interventions(evs: list[dict]) -> list[dict]:
    """Each operator intervention with the first later recovery signal of the same goal (and its latency)."""
    out = []
    for i, ev in enumerate(evs):
        if not is_intervention(ev):
            continue
        rec = None
        for later in evs[i + 1 :]:
            ph = later.get("phase")
            if (
                ph in ("unblocked", "delivered")
                or later["type"] in ("pr-merged",)
                or (later["type"] == "schedule" and (later.get("after") or {}).get("dispatch"))
            ):
                rec = later
                break
        out.append(
            {
                "id": ev["id"],
                "ts": ev["ts"],
                "type": ev["type"],
                "session": ev.get("session"),
                "reason": ev.get("reason", "")[:160],
                "source": ev["source"],
                "confidence": ev.get("confidence"),
                "next_recovery": rec["type"] if rec else None,
                "recovery_ts": rec["ts"] if rec else None,
                "recovery_item": rec.get("item") if rec else None,
                "latency_s": round(rec["t"] - ev["t"], 1) if rec else None,
            }
        )
    return out


# =========================================================================== metrics


def slot_series(evs: list[dict], *, merge: bool = True) -> list[dict]:
    rows = []
    for e in evs:
        if e["type"] != "schedule":
            continue
        a = e.get("after") or {}
        active = len(a.get("active") or [])
        free = a.get("free_slots")
        rows.append(
            {
                "t": e["t"],
                "ts": e["ts"],
                "active": active,
                "free": free,
                "ready": len(a.get("ready") or []),
                "dispatch": len(a.get("dispatch") or []),
                "queued": len(a.get("queued") or []),
                "blocked_by_total": a.get("blocked_by_total"),
                "roots": len(a.get("blocked_roots") or []),
                "outcome": a.get("outcome"),
                "waiting": len(a.get("waiting") or []),
            }
        )
    rows.sort(key=lambda r: r["t"])
    if not merge:  # metrics: every record, so the 1 h telemetry-hole cap applies to real gaps
        return rows
    # identical consecutive rows add nothing to a history table
    dedup = []
    for r in rows:
        if dedup and all(dedup[-1][k] == r[k] for k in ("active", "free", "ready", "dispatch", "outcome")):
            continue
        dedup.append(r)
    return dedup


def time_weighted(series: list[dict], end: float, fn: Any) -> tuple[float, float]:
    """(seconds where fn(row) is true, total seconds) over a step series; fn None = row not observed."""
    hit = total = 0.0
    for i, r in enumerate(series):
        nxt = series[i + 1]["t"] if i + 1 < len(series) else end
        dt = max(0.0, nxt - r["t"])
        dt = min(dt, 3600.0)  # a gap > 1 h is a telemetry hole, not an observed state
        v = fn(r)
        if v is None:
            continue
        total += dt
        if v:
            hit += dt
    return hit, total


AUTONOMOUS_START_TYPES = frozenset({"executor-spawned", "schedule", "item-state-change", "reservation-acquired"})


def _mentions(e: dict, item: str, pr: str) -> bool:
    text = str(e.get("reason") or "")
    return bool((item and item in text) or (pr and (f"#{pr}" in text or f"PR {pr}" in text)))


def goal_metrics(view: View, goal: str) -> dict:
    evs = view.for_goal(goal)
    start, end = view.window(evs)
    dur = max(end - start, 1.0)
    live = view.meta.get("mode") == "live"
    history = evs
    # only the window counts: a schedule written before it describes the past campaign, not this experiment
    stale_schedule = next((e for e in reversed(history) if e["t"] < start and e["type"] == "schedule"), None)
    evs = [e for e in evs if e["t"] >= start]
    segs = obs_lifecycle.segments(view.events, goal, view.lifecycle_end(end)) if live else []
    base_ev = next((e for e in history if e["type"] == "goal-baseline"), None)
    base = (base_ev or {}).get("after") or {}
    inter = [e for e in evs if is_intervention(e)]
    suspected = [e for e in evs if e.get("operator") == "suspected"]
    escal = [e for e in evs if e.get("phase") == "escalated" or e["type"] in ESCALATED_TYPES]
    done = [e for e in evs if e["type"] == "item-state-change" and e.get("after") == "done"]
    provenance = obs_lifecycle.delivery_provenance(history, base, view.item_pr.get(goal) or {}, segs, start)
    # LIVE counts only work whose execution inside the experiment is evidenced
    delivered = provenance.pop("events") if live else done
    prs = set((view.item_pr.get(goal) or {}).values())
    merged = [e for e in evs if e["type"] == "pr-merged" and e.get("pr") in prs]
    deliveries = delivered if live else (delivered or merged)
    delivery_basis = "fact" if delivered else ("inferred" if deliveries else "unavailable")
    series = slot_series(evs, merge=False)
    m: dict[str, Any] = {}

    # --- Time To First Intervention / Human Intervention Count
    # the clock starts at the first autonomous act (a dispatch, schedule or item change), so the order that
    # launches the campaign is not counted as its first intervention
    seen_at = next((s["start"] for s in segs if s["phase"] == obs_lifecycle.EXECUTING), None)
    acted_at = next((e["t"] for e in evs if e["type"] in AUTONOMOUS_START_TYPES), None)
    auto0 = min((t for t in (seen_at, acted_at) if t is not None), default=None)
    # historical data has no lifecycle: only an order followed by autonomous work is known to have launched it
    if live:  # from the baseline record, never from whether the first pass happened to see activity
        fresh_start = not obs_lifecycle.running_at(base, base.get("running") or {}, base.get("done") or [])
    else:
        fresh_start = auto0 is not None
    category = obs_lifecycle.classify_interventions(inter, auto0, fresh_start)
    all_inter, inter = inter, [e for e in inter if category[e["id"]] == obs_lifecycle.REQUIRED]
    # initialization and questions stay on the timeline but do not make an incident operator-resolved
    incidents = build_incidents(
        [{**e, "operator": "none"} if category.get(e["id"], "required") != "required" else e for e in evs]
    )
    later = [e for e in inter if auto0 is not None and e["t"] > auto0]
    first = later[0]["t"] - auto0 if later and auto0 is not None else None
    m["ttfi"] = _m(
        round(first, 1) if first is not None else None,
        "s",
        "fact" if first is not None else "unavailable",
        "time from the first autonomous act in the window to the next operator-confirmed intervention",
        autonomy_started=utc_iso(auto0) if auto0 is not None else None,
        interventions_before_autonomy=len(all_inter) - len(later),
        note="" if first is not None else "no intervention after autonomous work started",
    )
    linked = any(goal in v for v in view.links.values())
    m["hic"] = _m(
        len(inter) if linked or inter else None,
        "count",
        "fact" if linked else ("partial" if inter else "unavailable"),
        "operator-confirmed interventions needed to continue (initialization and questions excluded)",
        by_type=dict(Counter(e["type"] for e in inter)),
        by_category=dict(Counter(category.values())),
        suspected=len(suspected),
        duplicate_marks=sum(1 for e in evs if e.get("phase") == "duplicate"),
        missing="" if linked else "no session is linked to this goal: only manual marks are counted",
    )
    # --- Autonomous Runtime: window time not spent waiting for the operator
    waiting = 0.0
    esc_open: float | None = None
    for e in evs:
        top = (view.sessions.get(e.get("session") or "") or {}).get("kind") != "subagent"
        opens = e["type"] == "operator-wait-opened" or (
            top and (e.get("phase") == "escalated" or e["type"] in ESCALATED_TYPES)
        )
        if opens and esc_open is None:
            esc_open = e["t"]
        elif esc_open is not None and (is_intervention(e) or e.get("phase") == "unblocked" or goal_recovered(e)):
            waiting += max(0.0, e["t"] - esc_open)
            esc_open = None
    if esc_open is not None:
        waiting += max(0.0, end - esc_open)
    gaps = [b["t"] - a["t"] for a, b in zip([{"t": start}, *inter], [*inter, {"t": end}], strict=False)]
    m["autonomous_runtime"] = _m(
        round(dur - waiting, 1),
        "s",
        "inferred",
        "window duration minus time between a top-level escalation or operator wait and the next "
        "intervention or recovery",
        window_s=round(dur, 1),
        waiting_for_operator_s=round(waiting, 1),
        longest_stretch_without_intervention_s=round(max(gaps), 1) if gaps else None,
    )
    if live:
        spent = obs_lifecycle.phase_seconds(segs)
        autonomous = sum(spent[p] for p in obs_lifecycle.AUTONOMOUS_PHASES)
        started_at = obs_lifecycle.active_start(segs)
        order = next((e["t"] for e in all_inter if category[e["id"]] == obs_lifecycle.INITIAL_ORDER), None)
        order_lead = max(0.0, started_at - order) if order is not None and started_at is not None else 0.0
        m["autonomous_runtime"] = _m(
            round(autonomous, 1) if segs else None,
            "s",
            "inferred" if segs else "unavailable",
            "time with observed executors, or waiting for resources/events after autonomous work started",
            window_s=round(dur, 1),
            active_work_start=utc_iso(order if order_lead else started_at) if started_at is not None else None,
            initialization_s=round(spent[obs_lifecycle.INITIALIZATION] + order_lead, 1),
            recovery_s=spent[obs_lifecycle.RECOVERY],
            waiting_for_operator_s=spent[obs_lifecycle.WAITING_OPERATOR],
            phases_s=spent,
        )
    # --- Escalation rate / unnecessary escalation rate
    nd = len(deliveries)
    m["escalation_rate"] = _m(
        round(len(escal) / nd, 3) if nd else None,
        "escalations per delivered item",
        "inferred" if nd else "unavailable",
        "escalation-phase events / delivered items",
        escalations=len(escal),
        per_hour=round(len(escal) / (dur / 3600), 3),
        by_type=dict(Counter(e["type"] for e in escal)),
    )
    judged = [view.classes[e["id"]] for e in escal if e["id"] in view.classes]
    if judged:
        un = sum(1 for c in judged if c["verdict"] == "unnecessary")
        m["unnecessary_escalation_rate"] = _m(
            round(un / len(judged), 3),
            "ratio",
            "fact",
            "escalations classified unnecessary / escalations classified",
            classified=len(judged),
            unclassified=len(escal) - len(judged),
        )
    else:
        m["unnecessary_escalation_rate"] = _unavailable(
            "ratio",
            "escalations classified unnecessary / escalations classified",
            "no independent audit classification recorded (use the classify command)",
        )
    # --- Autonomous recovery rate / recovery latency
    closed = [i for i in incidents if i.get("closed_t")]
    auto = [i for i in closed if i["autonomous"]]
    m["autonomous_recovery_rate"] = _m(
        round(len(auto) / len(closed), 3) if closed else None,
        "ratio",
        "inferred" if closed else "unavailable",
        "closed incidents without an operator intervention / closed incidents",
        closed=len(closed),
        still_open=len(incidents) - len(closed),
    )
    lat = [i["closed_t"] - i["opened_t"] for i in closed]
    unb = []
    blocked_at: dict[str, float] = {}
    for e in evs:
        if e["type"] == "item-state-change":
            if e.get("after") == "blocked":
                blocked_at[e["item"]] = e["t"]
            elif e.get("before") == "blocked" and e["item"] in blocked_at:
                unb.append(e["t"] - blocked_at.pop(e["item"]))
    m["recovery_latency"] = _m(
        _dist(lat),
        "s",
        "inferred" if lat else "unavailable",
        "incident open -> recovered",
        blocked_to_unblocked=_dist(unb),
    )
    # --- Executor utilization / idle with ready work
    if series and any(isinstance(r["free"], int) for r in series):
        busy, tot = time_weighted(series, end, lambda r: r["active"] > 0)
        cap_used = cap_tot = 0.0
        for i, r in enumerate(series):
            nxt = series[i + 1]["t"] if i + 1 < len(series) else end
            dt = min(max(0.0, nxt - r["t"]), 3600.0)
            if isinstance(r["free"], int):
                cap = r["active"] + r["free"]
                if cap:
                    cap_used += dt * r["active"] / cap
                    cap_tot += dt
        idle_ready, _ = time_weighted(
            series,
            end,
            lambda r: None if not isinstance(r["free"], int) else r["free"] > 0 and r["ready"] > 0 and r["active"] == 0,
        )
        idle_none, _ = time_weighted(
            series,
            end,
            lambda r: (
                None if not isinstance(r["free"], int) else r["free"] > 0 and r["ready"] == 0 and r["active"] == 0
            ),
        )
        free_ready, _ = time_weighted(
            series, end, lambda r: None if not isinstance(r["free"], int) else r["free"] > 0 and r["ready"] > 0
        )
        m["executor_utilization"] = _m(
            round(cap_used / cap_tot, 3) if cap_tot else None,
            "ratio",
            "fact" if cap_tot else "unavailable",
            "time-weighted active / (active + free slots) from schedule records",
            observed_s=round(tot, 1),
            any_active_ratio=round(busy / tot, 3) if tot else None,
            samples=len(series),
            max_active=max(r["active"] for r in series),
        )
        m["idle_with_ready_work"] = _m(
            round(idle_ready, 1),
            "s",
            "fact",
            "no executor active while a free slot and a ready item exist",
            free_slot_with_ready_s=round(free_ready, 1),
            idle_without_ready_work_s=round(idle_none, 1),
        )
        amp = [
            r["blocked_by_total"] / r["roots"] for r in series if isinstance(r["blocked_by_total"], int) and r["roots"]
        ]
        m["blockage_amplification"] = _m(
            round(amp[-1], 2) if amp else None,
            "blocked items per root block",
            "fact" if amp else "unavailable",
            "schedule.blocked_by_total / len(schedule.blocked_roots), last value",
            max=round(max(amp), 2) if amp else None,
            last_roots=series[-1]["roots"],
            last_blocked_by_total=series[-1]["blocked_by_total"],
        )
    else:
        for k, u, d in (
            ("executor_utilization", "ratio", "active / (active + free slots)"),
            ("idle_with_ready_work", "s", "idle slot with ready work"),
            ("blockage_amplification", "ratio", "blocked_by_total / roots"),
        ):
            m[k] = _unavailable(u, d, "no schedule record with free_slots in the window")
    if live:
        used = obs_lifecycle.utilization(segs)
        m["executor_utilization"] = _m(
            used.pop("value"),
            "ratio",
            "inferred" if used["observed_s"] else "unavailable",
            "executors observed writing / capacity, only while the campaign runs and every recorded one is observed",
            **used,
        )
        if "idle_with_ready_work" in m:
            idle = obs_lifecycle.idle_with_ready(segs, series, end)
            m["idle_with_ready_work"] = _m(
                idle, "s", "inferred" if idle is not None else "unavailable", "no executor observed while a ready "
                "item and a free slot are recorded",
            )  # fmt: skip
    elif m["executor_utilization"].get("basis") == "fact":
        m["executor_utilization"].update(basis="estimate", note="recorded schedule state, not observed activity")
    # --- Sustained throughput (with denominator changes)
    hours = (m["autonomous_runtime"]["value"] or 0) / 3600 if live else dur / 3600
    adds = sum(1 for e in evs if e["type"] == "item-added")
    rems = sum(1 for e in evs if e["type"] == "item-removed")
    per_h: dict[str, int] = Counter(time.strftime("%Y-%m-%d %H:00", time.gmtime(e["t"])) for e in deliveries)
    m["sustained_throughput"] = _m(
        round(nd / hours, 3) if hours else None,
        "items/h",
        delivery_basis,
        "delivered items per hour: LIVE new work per autonomous hour; HISTORICAL done items (or merged goal PRs) "
        "per window hour",
        delivered=nd,
        window_h=round(dur / 3600, 2),
        rate_hours=round(hours, 2),
        items_added=adds,
        items_removed=rems,
        hourly=dict(sorted(per_h.items())),
    )
    # --- Review amplification
    spawns = [e for e in evs if e["type"] == "executor-spawned"]
    reviews = [e for e in spawns if "review" in str((e.get("data") or {}).get("subagent_type", "")).lower()]
    gh_rev = [e for e in evs if e["type"] == "pr-review-change"]
    m["review_amplification"] = _m(
        round(len(reviews) / nd, 3) if nd else None,
        "review runs per delivered item",
        "inferred" if nd else "unavailable",
        "reviewer sub-agent spawns / delivered items",
        review_spawns=len(reviews),
        executor_spawns=len(spawns) - len(reviews),
        github_review_changes=len(gh_rev),
    )
    # --- Human intervention dependency
    dep = undetermined = 0
    for d in deliveries:
        item, pr = str(d.get("item") or ""), str(d.get("pr") or "")
        starts = [
            e["t"]
            for e in evs
            if e["type"] == "item-state-change"
            and e.get("item") == item
            and e.get("after") in ("running", "ready")
            and e["t"] <= d["t"]
        ]
        span = [e for e in inter if (max(starts) if starts else start) <= e["t"] <= d["t"]]
        named = [e for e in span if _mentions(e, item, pr)]
        if named or (starts and span):
            dep += 1
        elif not starts and span:
            undetermined += 1  # the item's start was not observed: an intervention may or may not concern it
    m["human_intervention_dependency"] = _m(
        round(dep / nd, 3) if nd else None,
        "ratio",
        "inferred" if nd else "unavailable",
        "delivered items with an operator intervention between the item's observed start and its delivery "
        "(or naming the item/PR) / delivered items",
        dependent=dep,
        undetermined=undetermined,
        delivered=nd,
    )
    m["publication"] = {
        "attempts": sum(1 for e in evs if e["type"] == "publish-attempt"),
        "results": dict(Counter(str(e.get("after")) for e in evs if e["type"] == "publish-result")),
        "direct_merge_attempts": sum(1 for e in evs if e["type"] == "direct-merge-attempt"),
        "manual_merge_requests": sum(1 for e in evs if e["type"] == "manual-merge-request"),
        "prs_merged": len(merged),
        "ci_failures": sum(1 for e in evs if e["type"] == "pr-ci-change" and e.get("after") == "failure"),
    }
    m["reconciliation"] = {
        "stop_decisions": dict(Counter(str(e.get("after")) for e in evs if e["type"] == "stop-decision")),
        "recovery_signals": sum(1 for e in evs if e["type"] == "recovery-signal"),
        "reclaims": sum(1 for e in evs if e["type"] == "reservation-reclaimed"),
        "settled": dict(Counter(str(e.get("after")) for e in evs if e["type"] == "executor-settled")),
        "owner_changes": sum(1 for e in evs if e["type"] == "lease-owner-change"),
        "epoch_changes": sum(1 for e in evs if e["type"] == "lease-epoch-change"),
        "compactions": sum(1 for e in evs if e["type"] == "compaction"),
        "hook_refusals": sum(1 for e in evs if e["type"] in ("hook-refusal", "permission-denied")),
    }
    m["tokens"] = token_metrics(view, goal, nd, start if live else 0.0)  # HISTORICAL has no window cutoff
    return {
        "goal": goal,
        "window": {"start": utc_iso(start), "end": utc_iso(end), "hours": round(dur / 3600, 2)},
        "baseline": baseline_section(base_ev, stale_schedule),
        "current": current_section(view, goal, segs),
        "delta": {
            "work": provenance,
            "blockages_new": [b for b in blockages(evs) if b["kind"] != "baseline"],
            "operator": [{"ts": e["ts"], "type": e["type"], "category": category[e["id"]]} for e in all_inter][-100:],
        },
        "metrics": m,
        "incidents": incidents,
        "interventions": link_interventions(evs),
        "slots": slot_series(evs)[-200:],
        "progress": progress(view, goal, evs),
        "waits": wait_distribution(evs),
        "blockages": blockages(evs),
        "events": len(evs),
        "event_types": dict(Counter(e["type"] for e in evs)),
    }


def role_of(view: View, session: str) -> str:
    s = view.sessions.get(session) or {}
    if s.get("kind") != "subagent":
        return "orchestrator"
    t = str(s.get("agent_type") or "").lower()
    return "reviewer" if "review" in t else "executor"


def token_metrics(view: View, goal: str, delivered: int, start: float) -> dict:
    sess = {s for s, gs in view.links.items() if goal in gs}
    sess |= {k for k, v in view.sessions.items() if v.get("parent") in sess}
    last: dict[tuple[str, str], dict] = {}
    excluded = 0
    for r in iter_jsonl(view.exp.tokens_path):
        if r.get("s") in sess and float(r.get("t") or 0) < start:
            excluded += 1  # a re-discovered transcript replays history: not usage of this experiment
        elif r.get("s") in sess:
            last[(r["s"], r["m"])] = r  # one row per API message (the last usage wins)
    by_role: dict[str, dict] = defaultdict(lambda: Counter())
    for (s, _), r in last.items():
        c = by_role[role_of(view, s)]
        for k in ("in", "cr", "w5", "w1", "out", "th"):
            c[k] += int(r.get(k) or 0)
        c["requests"] += 1
    out = {}
    total_w = 0.0
    for role, c in by_role.items():
        w = c["in"] * W_IN + c["cr"] * W_CR + (c["w5"] + c["w1"]) * W_CW + c["out"] * W_OUT
        total_w += w
        out[role] = {
            "input": c["in"],
            "cache_read": c["cr"],
            "cache_write": c["w5"] + c["w1"],
            "cache_write_1h": c["w1"],
            "output": c["out"],
            "thinking": c["th"],
            "requests": c["requests"],
            "weighted": round(w),
        }
    comp = [e for e in view.for_goal(goal) if e["type"] == "compaction"]
    return {
        "by_role": out,
        "sessions": len(sess),
        "weighted_total": round(total_w),
        "weighted_per_delivered_item": round(total_w / delivered) if delivered else None,
        "compactions": sum(1 for e in comp if e["t"] >= start),
        "excluded_before_window": excluded,
        "weights": {"input": W_IN, "cache_read": W_CR, "cache_write": W_CW, "output": W_OUT},
        "basis": "fact" if out else "unavailable",
    }


def progress(view: View, goal: str, evs: list[dict]) -> list[dict]:
    rows = []
    for s in view.snapshots:
        g = (s.get("goals") or {}).get(goal)
        if g:
            rows.append(
                {
                    "ts": s["ts"],
                    "items": g.get("items"),
                    "accepted": g.get("accepted"),
                    "criteria_met": g.get("criteria_met"),
                    "total": g.get("total"),
                }
            )
    out = []
    for r in rows:  # changes only
        if not out or (out[-1]["items"], out[-1]["accepted"]) != (r["items"], r["accepted"]):
            out.append(r)
    done = [e for e in evs if e["type"] == "item-state-change" and e.get("after") == "done"]
    return out[-100:] + [{"ts": e["ts"], "delivered": e["item"]} for e in done[-100:]]


def wait_distribution(evs: list[dict]) -> dict:
    opened: dict[str, tuple[float, str]] = {}
    durs: dict[str, list[float]] = defaultdict(list)
    for e in evs:
        if e["type"] in ("wait-opened", "operator-wait-opened"):
            opened[_wait_key(e)] = (e["t"], (e.get("after") or {}).get("kind") or "?")
        elif e["type"] in ("wait-state-change", "operator-wait-state-change", "wait-removed"):
            k = _wait_key(e)
            if k in opened:
                t0, kind = opened.pop(k)
                durs[kind].append(e["t"] - t0)
    return {
        "closed": {k: _dist(v) for k, v in durs.items()},
        "open": dict(Counter(kind for _, kind in opened.values())),
    }


def _wait_key(e: dict) -> str:
    # the per-wait sub key is the third part of the event key; events carry only the item, so use goal+item+kind
    after = e.get("after") if isinstance(e.get("after"), dict) else (e.get("before") or {})
    kind = (after or {}).get("kind") if isinstance(after, dict) else ""
    return f"{e.get('goal')}|{e.get('item')}|{kind or ''}"


def blockages(evs: list[dict]) -> list[dict]:
    out = []
    for e in evs:
        if e["type"] == "item-state-change" and e.get("after") == "blocked":
            out.append({"ts": e["ts"], "item": e["item"], "reason": e.get("reason", "")[:160], "kind": "item"})
        elif e["type"] == "item-block-reason-change":
            out.append({"ts": e["ts"], "item": e["item"], "reason": str(e.get("after"))[:160], "kind": "reason"})
        elif e["type"] in ("executor-blocked", "executor-handback") and e.get("phase") == "detected":
            out.append({"ts": e["ts"], "item": e.get("item"), "reason": e.get("reason", "")[:160], "kind": e["type"]})
        elif e["type"] == "goal-baseline":
            for iid, why in ((e.get("after") or {}).get("blocked") or {}).items():
                out.append({"ts": e["ts"], "item": iid, "reason": str(why)[:160], "kind": "baseline"})
    return out[-300:]


def baseline_section(base_ev: dict | None, stale_schedule: dict | None) -> dict:
    """The inherited state: reported, never counted."""
    base = (base_ev or {}).get("after") or {}
    old = (stale_schedule or {}).get("after") or {}
    return {
        "observed": (base_ev or {}).get("ts"),
        "status": base.get("status"),
        "stopped": base.get("stopped"),
        "items": base.get("items"),
        "total": base.get("total"),
        "accepted": base.get("accepted"),
        "blocked": sorted(base.get("blocked") or {}),
        "recorded_running": base.get("running"),  # None: baseline of an older observer
        "stale_schedule": {"at": stale_schedule["ts"], "active": old.get("active")} if stale_schedule else None,
    }


def current_section(view: View, goal: str, segs: list[dict]) -> dict:
    snap = next((s for s in reversed(view.snapshots) if goal in (s.get("goals") or {})), None)
    row = (snap or {}).get("goals", {}).get(goal) or {}
    last = segs[-1] if segs else {}
    executors = last.get("executors") or []
    return {
        "as_of": (snap or {}).get("ts"),
        "stopped": row.get("stopped"),
        "status": row.get("status"),
        "items": row.get("items"),
        "accepted": row.get("accepted"),
        "phase": last.get("phase") or "unavailable",
        "executors_recorded_running": sum(1 for e in executors if "recorded" not in e),
        "executors_observed": sum(1 for e in executors if e["status"] == "confirmed"),
        "executors_unconfirmed": [e for e in executors if e["status"] != "confirmed"],
    }


# =========================================================================== build / render


def build(exp: Experiment, goals: list[str] | None = None) -> dict:
    view = View(exp)
    gl = goals or view.goals()
    st = view.state.get("stats") or {}
    snaps = view.snapshots
    overhead = {}
    if snaps:
        last = snaps[-1].get("observer") or {}
        overhead = {
            "cpu_s": last.get("cpu_s"),
            "rss_mb": last.get("rss_mb"),
            "ticks": st.get("ticks"),
            "mean_tick_s": round(st["tick_s"] / st["ticks"], 4) if st.get("ticks") else None,
            "max_tick_s": st.get("max_tick_s"),
            "bytes_read": st.get("bytes"),
        }
    data_bytes = sum(p.stat().st_size for p in exp.root.glob("*.jsonl"))
    return {
        "experiment": exp.root.name,
        "mode": view.meta.get("mode"),
        "generated": utc_iso(),
        "created": view.meta.get("created"),
        "stopped": view.meta.get("stopped_at"),
        "running": exp.pid_path.exists(),
        "events": len(view.events),
        "observer_overhead": overhead,
        "data_bytes": data_bytes,
        "goals": {g: goal_metrics(view, g) for g in gl},
        "sessions": {
            "observed": len(view.sessions),
            "linked": sum(1 for s in view.links if view.links[s]),
            "subagents": sum(1 for s in view.sessions.values() if s.get("kind") == "subagent"),
        },
        "limits": TELEMETRY_LIMITS,
    }


TELEMETRY_LIMITS = [
    "An executor counts as observed only while its transcript is written (5 min window): a long silent tool "
    "call reads as unconfirmed, and unconfirmed time is excluded from utilization, not counted as idle.",
    "Lifecycle phases are derived per observer pass (inferred); time with no running observer has no phase.",
    "A question is recognised only by a trailing question mark; any other operator message counts as input.",
    "Work finished in the window counts as new only with an observed start and an in-window merged PR.",
    "Goal Records hold only current state; transitions between two observer passes (15 s) collapse into one.",
    "HISTORICAL mode has no Goal Record history: item transitions before the run are unavailable; "
    "deliveries fall back to PR merges of goal items (inferred), slots to reconcile-log schedules.",
    "Interventions outside Claude Code (GitHub UI clicks, settings, verbal) are visible only through a manual "
    "mark; GitHub merges are never attributed to the Operator (shared account).",
    "question-to-operator, manual-merge-request and refusal-candidate are text heuristics (inferred).",
    "Token rows are last-usage per API message; sessions are attributed to a goal only through lease, "
    "reconcile log, goal commands, stop-hook feedback or a parent session.",
    "Unnecessary Escalation Rate needs an independent audit verdict per escalation (classify command).",
    "A session bound to several goals counts its tokens in each of them; per-goal token totals can overlap.",
    "Operator messages are recognised by origin.kind = human in the transcript (app-injected blocks and "
    "compaction summaries excluded); a client that does not set it makes HIC undercount (HIC is "
    "unavailable without linked sessions).",
    "Reconcile logs are read from the main checkout and from worktrees under <parent>/_wt/<repo>/ and "
    ".claude/worktrees/ (list refreshed every 4th pass); worktrees elsewhere are not seen.",
    "LIVE checks the size of every known transcript each pass (reads are size-gated); state.json keeps "
    "one cursor per file.",
    "A line longer than 8 MB is skipped and reported as line-too-long; its event is lost.",
]


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:,.3f}".rstrip("0").rstrip(".")
    return str(v)


def render_markdown(rep: dict) -> str:
    L = [
        f"# Autonomy Observer report: {rep['experiment']}",
        "",
        f"Mode **{rep['mode']}**, generated {rep['generated']}, events {rep['events']}, running: {rep['running']}.",
        "",
    ]
    oh = rep.get("observer_overhead") or {}
    if oh:
        L += [
            f"Observer overhead (process that wrote the last snapshot): CPU {oh.get('cpu_s')} s, "
            f"RSS {oh.get('rss_mb')} MB, ticks {oh.get('ticks')}, "
            f"mean tick {oh.get('mean_tick_s')} s, max tick {oh.get('max_tick_s')} s, bytes read "
            f"{oh.get('bytes_read')}, data {rep.get('data_bytes')} B.",
            "",
        ]
    for g, gm in rep["goals"].items():
        w = gm["window"]
        L += [
            f"## Goal `{g}`",
            "",
            f"Window {w['start']} .. {w['end']} ({w['hours']} h), {gm['events']} events.",
            "",
            "### Baseline, current state, experiment delta",
            "",
            *_campaign_lines(gm),
            "",
            "### Metrics",
            "",
            "| Metric | Value | Unit | Basis | Detail |",
            "|---|---|---|---|---|",
        ]
        for k, m in gm["metrics"].items():
            if not isinstance(m, dict) or "value" not in m:
                continue
            extra = {
                x: y for x, y in m.items() if x not in ("value", "unit", "basis", "definition") and y not in ("", None)
            }
            val = m["value"]
            if isinstance(val, dict):
                val = ", ".join(f"{a}={b}" for a, b in val.items())
            L.append(
                f"| {k} | {_fmt(val)} | {m['unit']} | {m['basis']} | "
                f"{json.dumps(extra, ensure_ascii=False)[:300].replace('|', '/')} |"
            )
        L += [
            "",
            "### Publication / reconciliation",
            "",
            f"- publication: `{json.dumps(gm['metrics']['publication'])}`",
            f"- reconciliation: `{json.dumps(gm['metrics']['reconciliation'])}`",
            "",
        ]
        tk = gm["metrics"]["tokens"]
        L += [
            "### Tokens by role",
            "",
            "| Role | Input | Cache read | Cache write | Output | Requests | Weighted |",
            "|---|---|---|---|---|---|---|",
        ]
        for role, c in tk["by_role"].items():
            L.append(
                f"| {role} | {c['input']} | {c['cache_read']} | {c['cache_write']} | {c['output']} | "
                f"{c['requests']} | {c['weighted']} |"
            )
        L += [
            "",
            f"Weighted total {tk['weighted_total']}, per delivered item {_fmt(tk['weighted_per_delivered_item'])},"
            f" compactions {tk['compactions']}, sessions {tk['sessions']}.",
            "",
        ]
        L += [
            "### Interventions -> recovery",
            "",
            "| Time | Type | Next recovery | Latency s | Excerpt |",
            "|---|---|---|---|---|",
        ]
        for i in gm["interventions"][-40:]:
            L.append(
                f"| {i['ts']} | {i['type']} | {i['next_recovery'] or 'none'} {i['recovery_item'] or ''} | "
                f"{_fmt(i['latency_s'])} | {(i['reason'] or '')[:80].replace('|', '/')} |"
            )
        L += [
            "",
            "### Incidents",
            "",
            "| Key | Opened | First | Phases | Interventions | Autonomous |",
            "|---|---|---|---|---|---|",
        ]
        for inc in gm["incidents"][-40:]:
            L.append(
                f"| {inc['key']} | {inc['opened']} | {inc['first']} | {', '.join(inc['phases'])} | "
                f"{len(inc['interventions'])} | {_fmt(inc['autonomous'])} |"
            )
        L += [
            "",
            "### Slot history (changes)",
            "",
            "| Time | Active | Free | Ready | Dispatch | Blocked-by | Roots | Outcome |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in gm["slots"][-40:]:
            L.append(
                f"| {r['ts']} | {r['active']} | {_fmt(r['free'])} | {r['ready']} | {r['dispatch']} | "
                f"{_fmt(r['blocked_by_total'])} | {r['roots']} | {r['outcome']} |"
            )
        L += ["", "### Blockages", ""]
        L += [f"- {b['ts']} `{b['item']}` ({b['kind']}): {b['reason']}" for b in gm["blockages"][-30:]]
        L += ["", f"### Waits: `{json.dumps(gm['waits'])}`", "", "### Progress", ""]
        L += [f"- {p['ts']}: {json.dumps({k: v for k, v in p.items() if k != 'ts'})}" for p in gm["progress"][-30:]]
        L.append("")
    L += ["## Telemetry limits", ""] + [f"- {x}" for x in rep["limits"]]
    return "\n".join(L) + "\n"


def _val(m: dict | None) -> str:
    m = m or {}
    v = m.get("value")
    if m.get("basis") == "unavailable":
        return "n/a (unavailable)"
    if isinstance(v, dict):
        v = v.get("median_s") if "median_s" in v else ", ".join(f"{a}={b}" for a, b in v.items())
    return f"{_fmt(v)} ({m.get('basis', 'n/a')})"


def _campaign_lines(gm: dict) -> list[str]:
    """BASELINE / CURRENT STATE / EXPERIMENT DELTA, executors, campaign time and input for one goal."""
    base, cur, delta = gm["baseline"], gm["current"], gm["delta"]
    work, run = delta["work"], gm["metrics"].get("autonomous_runtime") or {}
    items = ", ".join(f"{k}={v}" for k, v in sorted((base.get("items") or {}).items())) or "n/a"
    accepted = base.get("accepted")
    recorded = base.get("recorded_running")
    if cur["phase"] == "unavailable":
        state = "phase n/a; executors n/a (no executor activity data in this experiment)"
    else:
        state = (
            f"phase {cur['phase']}; executors observed {cur['executors_observed']}; "
            f"recorded running {cur['executors_recorded_running']} ({len(cur['executors_unconfirmed'])} unconfirmed)"
        )
    return [
        f"- BASELINE: stopped={base.get('stopped')}, {items}; accepted {'n/a' if accepted is None else accepted}; "
        f"inherited blocks {len(base.get('blocked') or [])}; recorded running "
        f"{'n/a' if recorded is None else len(recorded)}",
        f"- CURRENT STATE: {state}",
        f"- EXPERIMENT DELTA: accepted {len(work['accepted_during_experiment'])} (new work "
        f"{len(work['new_work'])}, recovered {len(work['recovered'])}, undetermined "
        f"{len(work['undetermined'])}); new blocks {len(delta['blockages_new'])}; done before "
        f"{_fmt(work['done_before_experiment'])}",
        f"- campaign time: active since {run.get('active_work_start') or 'not started'}; initialization "
        f"{_fmt(run.get('initialization_s'))} s, recovery {_fmt(run.get('recovery_s'))} s, autonomous "
        f"{_fmt(run.get('value'))} s",
        f"- operator input by category: {json.dumps((gm['metrics'].get('hic') or {}).get('by_category') or {})}",
    ]


def render_summary(rep: dict, full_report: str = "") -> str:
    """Compact digest of a report (a few lines per goal) for a chat answer; the full report stays on disk."""
    oh = rep.get("observer_overhead") or {}
    L = [
        f"# Observer summary: {rep['experiment']}",
        "",
        f"Mode {rep['mode']}, running {rep['running']}, generated {rep['generated']}, events {rep['events']}, "
        f"observer CPU {oh.get('cpu_s', 'n/a')} s, RSS {oh.get('rss_mb', 'n/a')} MB (process that wrote the "
        "last snapshot).",
    ]
    for g, gm in rep["goals"].items():
        m = gm["metrics"]
        prog = (gm["progress"] or [{}])[-1]
        items = ", ".join(f"{k}={v}" for k, v in sorted((prog.get("items") or {}).items())) or "n/a"
        hic, esc, tok = m.get("hic") or {}, m.get("escalation_rate") or {}, m.get("tokens") or {}
        util, idle, run = (
            m.get("executor_utilization") or {},
            m.get("idle_with_ready_work") or {},
            m.get("autonomous_runtime") or {},
        )
        waits = gm.get("waits") or {}
        roles = ", ".join(f"{r}={c.get('weighted')}" for r, c in (tok.get("by_role") or {}).items()) or "none"
        weak = sorted(k for k, v in m.items() if isinstance(v, dict) and v.get("basis") in ("unavailable", "partial"))
        L += [
            "",
            f"## {g} ({gm['window']['hours']} h, {gm['events']} events)",
            *_campaign_lines(gm),
            f"- progress: {prog.get('total', 'n/a')} items ({items}); accepted {prog.get('accepted', 'n/a')}; "
            f"throughput {_val(m.get('sustained_throughput'))} items/h",
            f"- executors: utilization {_val(util)}, max active {util.get('max_active', 'n/a')}, idle with "
            f"ready work {_fmt(idle.get('value'))} s",
            f"- escalations: {esc.get('escalations', 'n/a')} {json.dumps(esc.get('by_type') or {})}; rate "
            f"{_val(esc)}; unnecessary {_val(m.get('unnecessary_escalation_rate'))}",
            f"- operator interventions: HIC {_val(hic)} {json.dumps(hic.get('by_type') or {})}; duplicate marks "
            f"{hic.get('duplicate_marks', 0)}; TTFI {_val(m.get('ttfi'))} s; dependency "
            f"{_val(m.get('human_intervention_dependency'))}",
            f"- blockages: new {len(gm['delta']['blockages_new'])}, inherited "
            f"{len(gm['baseline'].get('blocked') or [])}; amplification {_val(m.get('blockage_amplification'))}; "
            f"waiting for operator {_fmt(run.get('waiting_for_operator_s'))} s; open waits "
            f"{json.dumps(waits.get('open') or {})}",
        ]
        L += [f"  - {b['ts']} {b['item']} ({b['kind']}): {(b['reason'] or '-')[:100]}" for b in gm["blockages"][-3:]]
        L += [
            f"- recovery: autonomous {_val(m.get('autonomous_recovery_rate'))}, latency "
            f"{_val(m.get('recovery_latency'))} s, autonomous runtime {_val(run)} s",
            f"- tokens: weighted {tok.get('weighted_total', 'n/a')} ({roles}), per delivered item "
            f"{_fmt(tok.get('weighted_per_delivered_item'))}, compactions {tok.get('compactions', 0)}",
            f"- reliability: metrics without full basis: {', '.join(weak) or 'none'}",
        ]
    L += [
        "",
        f"{len(rep['limits'])} telemetry limits apply (see the full report). Key: executor activity is inferred "
        f"from transcript writes within {int(obs_lifecycle.ACTIVITY_WINDOW_S)} s; unobserved is not zero.",
    ]
    if full_report:
        L.append(f"Full report: {full_report}")
    return "\n".join(L) + "\n"


def render_comparison(reps: list[dict]) -> str:
    keys = [
        "ttfi",
        "hic",
        "autonomous_runtime",
        "escalation_rate",
        "unnecessary_escalation_rate",
        "autonomous_recovery_rate",
        "executor_utilization",
        "idle_with_ready_work",
        "blockage_amplification",
        "sustained_throughput",
        "review_amplification",
        "human_intervention_dependency",
    ]
    L = [
        "# Autonomy Observer comparison",
        "",
        "| Experiment | Goal | " + " | ".join(keys) + " |",
        "|" + "---|" * (len(keys) + 2),
    ]
    for r in reps:
        for g, gm in r["goals"].items():
            vals = []
            for k in keys:
                m = gm["metrics"].get(k) or {}
                v = m.get("value")
                if m.get("basis") == "unavailable":
                    v = None
                vals.append(_fmt(v) if not isinstance(v, dict) else _fmt(v.get("median_s")))
            L.append(f"| {r['experiment']} ({r['mode']}) | {g} | " + " | ".join(vals) + " |")
    return "\n".join(L) + "\n"


def timeline(exp: Experiment, goal: str = "", types: list[str] | None = None, limit: int = 0) -> list[str]:
    view = View(exp)
    evs = view.for_goal(goal) if goal else view.events
    if types:
        evs = [e for e in evs if e["type"] in types]
    if limit:
        evs = evs[-limit:]
    out = []
    for e in evs:
        bits = [
            e["ts"],
            e["type"],
            e.get("goal") or ",".join(view.goals_of(e)),
            e.get("item") or "",
            (e.get("session") or "")[:12],
            e.get("phase") or "",
            e.get("operator") or "",
            str(e.get("after"))[:60] if e.get("after") not in (None, "", {}) else "",
            (e.get("reason") or "")[:80],
        ]
        out.append(" | ".join(bits))
    return out
