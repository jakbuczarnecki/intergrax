"""Read-only collectors of the AUTONOMY OBSERVER.

Every collector turns the change of one existing source since its cursor into common events
(``obs_store.make_event``). No collector writes anywhere but through the returned lists; no collector
runs a mutating command. Sources (all verified against real data, see README "Data sources"):

* Goal Records         ``<git common dir>/igx-goals/<goal>.json`` + ``alloc.json`` (diff of snapshots)
* reconcile log        ``.tmp/session/autonomy/reconcile.jsonl`` (stop decisions, schedules, settlements)
* transcripts          Claude Code ``projects/<repo>*/<session>.jsonl`` and ``<session>/subagents/agent-*.jsonl``
* desktop registry     ``ClaudeDesktopProfiles/*/desktop/claude-code-sessions/**/local_*.json`` (whitelisted fields)
* session processes    ``ClaudeDesktopProfiles/*/code/sessions/<pid>.json`` (+ liveness of the pid)
* worktree ledger      ``<git common dir>/igx-worktree-ledger.jsonl``
* GitHub               ``gh pr list --json`` (read-only, rate-limited)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scripts.observer.obs_store import (
    complete_lines,
    digest,
    make_event,
    parse_iso,
    read_json,
    read_shared_from,
    redact,
)

ITEM_RE = re.compile(r"\b([A-Z]{2,6}(?:-[A-Z0-9]{1,6}){1,3}-\d{1,3}[a-z]?)\b")
SUMMARY_RE = re.compile(
    r"session is being continued from a previous conversation"
    r"|^\s*<artifact-content-authored-by-others/>\s*The summarized conversation"
)
APP_BLOCK_RE = re.compile(r"<(system-reminder|task-notification|local-command-[a-z]+)>.*?</\1>", re.S)
GOAL_TAG_RE = re.compile(r"\[goal ([a-z0-9][a-z0-9\-]{1,63})\]")
ESCALATION_RE = re.compile(r"(?m)^\s*\**\s*ESCALATION:\s*\**\s*([a-z\-]+)?(.*)$")
HANDBACK_RE = re.compile(r"(?m)^\s*\**\s*(DONE|BLOCKED)\s*:\s*(.*)$")
EXIT_RE = re.compile(r"Exit code (\d+)")
PR_URL_RE = re.compile(r"https://github\.com/[^/\s]+/[^/\s]+/pull/(\d+)")
MANUAL_MERGE_RE = re.compile(
    r"(?i)(merge (it |this |the pr )?(manually|by hand)|manual(ly)? merg|r[eę]czn\w* (merge|scal)|scal\w* r[eę]czn)"
)
REFUSAL_RE = re.compile(r"(?i)\b(I can(?:no|')t do|I won't|I will not|nie mog[eę] (tego )?wykona|odmawiam)\b")
TASK_ID_RE = re.compile(r"<task-id>([^<]+)</task-id>")
TASK_STATUS_RE = re.compile(r"<status>([^<]+)</status>")
TOOL_USE_RE = re.compile(r"<tool-use-id>([^<]+)</tool-use-id>")
CMD_NAME_RE = re.compile(r"<command-name>([^<]+)</command-name>")
CMD_ARGS_RE = re.compile(r"<command-args>([^<]*)</command-args>")
GOAL_CMD_RE = re.compile(
    r"igx_goal\s+(open|item|wait|wake|reserve|release|status|stop|resume|criterion|spec-sync|import-plan)\s+([a-z0-9][a-z0-9\-]*)"
)
OPT_RE = re.compile(r"--(id|state|reason|pr|head|kind|arg|executor)\s+(\"[^\"]*\"|'[^']*'|\S+)")

# transcript record types never needed (skipped before JSON parsing; checked on the line head)
_SKIP_TYPES = (
    b'"type":"data-flow-records"',
    b'"type":"api-request',
    b'"type":"attachment"',
    b'"type":"queue-operation"',
    b'"type":"custom-title"',
    b'"type":"last-prompt"',
    b'"type":"agent-name"',
    b'"type":"atis-latch"',
    b'"type":"file-history',
    b'"type":"tools-used"',
)

MAX_CHUNK = 8 * 1024 * 1024  # bytes read from one file per tick


class Ctx:
    """What the collectors share: experiment id, mode, state, clock and the event sink."""

    def __init__(self, exp: str, state: dict, *, now: Callable[[], float] = time.time, historical: bool = False):
        self.exp = exp
        self.state = state
        self.now = now
        self.historical = historical
        self.events: list[dict] = []
        self.tokens: list[dict] = []
        self.bytes_read = 0
        self.problems: list[str] = []

    def ev(self, **kw: Any) -> dict:
        ev = make_event(self.exp, **kw)
        self.events.append(ev)
        return ev

    # session -> goals association (also persisted so a restart keeps the links)
    def link(self, session: str, goal: str, how: str, ts: float, ref: str = "") -> None:
        if not session or not goal:
            return
        links = self.state.setdefault("links", {})
        goals = links.setdefault(session, [])
        if goal in goals:
            return
        goals.append(goal)
        self.ev(
            key=f"link|{session}|{goal}",
            type="session-linked",
            source="observer",
            ts=ts,
            goal=goal,
            session=session,
            reason=how,
            ref=ref,
            confidence="fact" if how in ("lease", "lease-owner", "reconcile-log", "parent") else "inferred",
        )


# =========================================================================== incremental file reader


def read_new_lines(ctx: Ctx, path: Path, cursor_key: str, *, from_end: bool = False) -> list[bytes]:
    """Complete new lines since the cursor. Truncation/rotation restarts from 0 (event ids dedupe)."""
    cursors = ctx.state.setdefault("cursors", {})
    cur = cursors.get(cursor_key)
    try:
        st = path.stat()
    except OSError:
        return []
    if cur is None:
        head = read_shared_from(path, 0, 256) or b""
        # from_end (LIVE baseline): existing content is state, not history
        cur = {"off": st.st_size if from_end else 0, "head": digest(head), "hl": len(head), "mt": 0}
        cursors[cursor_key] = cur
    if st.st_size == cur["off"] and st.st_mtime_ns == cur.get("mt"):
        return []
    if st.st_size < cur["off"]:
        cur["off"], cur["skip"] = 0, False  # truncated or replaced
    if cur["off"]:
        # a different file under the same name (rotation): compare the same head length
        head = read_shared_from(path, 0, int(cur.get("hl") or 0)) or b""
        if cur.get("hl") and digest(head) != cur.get("head"):
            cur["off"], cur["skip"] = 0, False
    chunk = read_shared_from(path, cur["off"], MAX_CHUNK)
    if chunk is None:
        ctx.problems.append(f"unreadable:{cursor_key}")
        return []
    skipped = 0
    if cur.get("skip"):  # inside an over-long line: drop bytes up to its end
        nl = chunk.find(b"\n")
        skipped = len(chunk) if nl < 0 else nl + 1
        cur["skip"] = nl < 0
        chunk = chunk[skipped:]
    lines, used = complete_lines(chunk)
    if not used and len(chunk) >= MAX_CHUNK and not cur.get("skip"):
        # one line longer than MAX_CHUNK: skip it instead of re-reading the same bytes forever
        skipped += len(chunk)
        cur["skip"] = True
        ctx.problems.append(f"line-too-long:{cursor_key}")
    elif cur.get("skip"):
        ctx.problems.append(f"line-too-long:{cursor_key}")
    used += skipped
    chunk_len = len(chunk) + skipped
    ctx.bytes_read += used
    cur["off"] += used
    cur["mt"] = st.st_mtime_ns if used == chunk_len else 0
    if int(cur.get("hl") or 0) < 256 and cur["off"]:
        head = read_shared_from(path, 0, 256) or b""
        cur["head"], cur["hl"] = digest(head), len(head)
    return lines


# =========================================================================== Goal Records


def _compact_goal(rec: dict) -> dict:
    items = {}
    for it in rec.get("items") or []:
        if not isinstance(it, dict) or "id" not in it:
            continue
        items[it["id"]] = {
            "state": it.get("state"),
            "attempts": it.get("attempts"),
            "after": sorted(it.get("after") or []),
            "criteria": sorted(redact(str(c), 200) for c in it.get("criteria") or []),
            "reason": redact(str(it.get("reason") or ""), 400),
            "wait": redact(str(it.get("wait") or ""), 400),
            "executor": it.get("executor") or "",
            "producer": it.get("producer") or "",
            "pr": str(it.get("pr") or ""),
            "head": it.get("head") or "",
            "retries": it.get("unchanged_retries") or 0,
            "scope": sorted(it.get("scope") or []),
        }
    crit = {}
    for c in rec.get("acceptance") or []:
        if isinstance(c, dict) and "id" in c:
            chk = c.get("check") or {}
            crit[c["id"]] = {
                "state": c.get("state"),
                "sig": digest(json.dumps(chk, sort_keys=True)),
                "revision": chk.get("revision") or "",
                "superseded": bool(c.get("superseded")),
            }
    sched = rec.get("schedule") or {}
    lease = rec.get("lease") or {}
    sched = rec.get("schedule") or {}
    return {
        "status": rec.get("status"),
        "stopped": bool(rec.get("stopped")),
        "stop_at": (rec.get("stop") or {}).get("at"),
        "owner": lease.get("owner") or "",
        "epoch": lease.get("epoch"),
        "sessions": list(lease.get("sessions") or []),
        "wake": (lease.get("wakeup") or {}).get("id") or "",
        "items": items,
        "capacity": (len(sched.get("active") or []) + sched["free_slots"])
        if isinstance(sched.get("free_slots"), int)
        else None,
        "crit": crit,
        "spec": sorted(f"{s.get('path')}@{s.get('blob')}" for s in rec.get("spec_refs") or [] if isinstance(s, dict)),
        "waits": {
            w.get("key") or digest(json.dumps(w, sort_keys=True)): {
                "state": w.get("state"),
                "kind": w.get("kind"),
                "item": w.get("item") or "",
                "arg": str(w.get("arg") or ""),
            }
            for w in rec.get("waits") or []
            if isinstance(w, dict)
        },
        "refusal": {k: (rec.get("refusal") or {}).get(k) for k in ("count", "digest", "key")},
        "recovery": rec.get("recovery"),
        "sched_at": sched.get("at"),
    }


def _alloc_seq(data: dict, r: dict, now: float) -> str:
    """alloc.json sequence number, or (when absent) a content and time digest so keys never collapse."""
    seq = data.get("seq")
    return str(seq) if seq is not None else "d" + digest(json.dumps(r, sort_keys=True, default=str), str(int(now)))[:12]


def schedule_summary(s: dict) -> dict:
    """The schedule fields every metric needs (ids only, no free text beyond the reason)."""
    out = {}
    for k in ("active", "ready", "dispatch", "queued", "dep_blocked", "accept", "observed"):
        v = s.get(k)
        if isinstance(v, list):
            out[k] = [str(x) for x in v]
    for k in ("free_slots", "blocked_by_total", "dep_blocked_total"):
        if isinstance(s.get(k), int):
            out[k] = s[k]
    out["outcome"] = s.get("outcome") or ""
    out["reason"] = redact(str(s.get("reason") or ""), 300)
    for k in ("resource_refusals", "scope_conflicts", "stale_reservations"):
        v = s.get(k)
        if isinstance(v, list):
            out[k] = [redact(json.dumps(x, sort_keys=True), 160) if not isinstance(x, str) else x for x in v][:20]
    roots = s.get("blocked_roots")
    if isinstance(roots, list):
        out["blocked_roots"] = [
            {"item": r.get("item"), "reason": redact(str(r.get("reason") or ""), 160), "state": r.get("state")}
            for r in roots
            if isinstance(r, dict)
        ]
    by = s.get("blocked_by")
    if isinstance(by, list):
        out["blocked_by"] = {
            str(b.get("item")): list(b.get("roots") or []) for b in by if isinstance(b, dict) and b.get("item")
        }
    waiting = s.get("waiting")
    if isinstance(waiting, list):
        out["waiting"] = [
            {k: w.get(k) for k in ("item", "on", "producer", "signalled")} for w in waiting if isinstance(w, dict)
        ]
    return out


def emit_schedule(ctx: Ctx, goal: str, sched: dict, *, session: str, source: str, ref: str) -> None:
    at = sched.get("at")
    if not isinstance(at, (int, float)):
        return
    ctx.ev(
        key=f"schedule|{goal}|{at}",
        type="schedule",
        source=source,
        ts=float(at),
        goal=goal,
        session=session,
        after=schedule_summary(sched),
        ref=ref,
    )


def collect_goals(ctx: Ctx, goals_dir: Path, wanted: list[str]) -> dict[str, dict]:
    """Diff every monitored Goal Record against its last snapshot; returns the parsed records."""
    gstate = ctx.state.setdefault("goals", {})
    parsed: dict[str, dict] = {}
    names = wanted or sorted(p.stem for p in goals_dir.glob("*.json") if p.stem != "alloc")
    for gid in names:
        path = goals_dir / f"{gid}.json"
        try:
            st = path.stat()
        except OSError:
            if gid in gstate and not gstate[gid].get("missing"):
                gstate[gid]["missing"] = True
                ctx.ev(
                    key=f"goal-missing|{gid}|{ctx.now():.0f}",
                    type="goal-missing",
                    source="goal-record",
                    ts=ctx.now(),
                    goal=gid,
                    confidence="fact",
                    ref=str(path.name),
                )
            continue
        prev = gstate.get(gid)
        sig = [st.st_mtime_ns, st.st_size]
        if prev and prev.get("sig") == sig:
            continue  # unchanged: no read at all
        rec = read_json(path)
        if not isinstance(rec, dict):
            ctx.problems.append(f"goal-unreadable:{gid}")  # partial/locked: retried next tick
            continue
        parsed[gid] = rec
        if not wanted and rec.get("status") != "active" and not prev:
            continue
        snap = _compact_goal(rec)
        now = ctx.now()
        ref = f"goal-record:{gid}@{st.st_mtime_ns}"
        if not prev:
            counts: dict[str, int] = {}
            for it in snap["items"].values():
                counts[it["state"]] = counts.get(it["state"], 0) + 1
            ctx.ev(
                key=f"goal-baseline|{gid}",
                type="goal-baseline",
                source="goal-record",
                ts=now,
                goal=gid,
                after={
                    "status": snap["status"],
                    "stopped": snap["stopped"],
                    "owner": snap["owner"],
                    "epoch": snap["epoch"],
                    "items": counts,
                    "total": len(snap["items"]),
                    "spec": snap["spec"],
                    "blocked": {
                        k: v["reason"] or v["wait"] for k, v in snap["items"].items() if v["state"] == "blocked"
                    },
                    "done": sorted(k for k, v in snap["items"].items() if v["state"] == "done"),
                    "running": {k: v["executor"] for k, v in snap["items"].items() if v["state"] == "running"},
                    "accepted": sum(
                        1
                        for v in snap["items"].values()
                        if v["state"] == "done"
                        and v["criteria"]
                        and all((snap["crit"].get(c) or {}).get("state") == "met" for c in v["criteria"])
                    ),
                },
                ref=ref,
                data={"order": redact(str(rec.get("order") or ""), 200)},
            )
            for s in snap["sessions"] + [snap["owner"]]:
                ctx.link(s, gid, "lease", now, ref)
        else:
            _diff_goal(ctx, gid, prev["snap"], snap, now, ref)
        sched = rec.get("schedule")
        if isinstance(sched, dict):
            emit_schedule(ctx, gid, sched, session=snap["owner"], source="goal-record", ref=ref)
        gstate[gid] = {"sig": sig, "snap": snap}
    return parsed


def _diff_goal(ctx: Ctx, gid: str, a: dict, b: dict, now: float, ref: str) -> None:
    k = f"{gid}|{ref}"
    owner = b["owner"]

    def ev(kind: str, sub: str, **kw: Any) -> None:
        ctx.ev(
            key=f"{kind}|{k}|{sub}",
            type=kind,
            source="goal-record",
            ts=now,
            goal=gid,
            session=kw.pop("session", owner),
            ref=ref,
            **kw,
        )

    if (a["status"], a["stopped"]) != (b["status"], b["stopped"]):
        phase = "intervention" if b["stopped"] and not a["stopped"] else ""
        ev(
            "goal-status-change",
            "",
            before={"status": a["status"], "stopped": a["stopped"]},
            after={"status": b["status"], "stopped": b["stopped"]},
            phase=phase,
        )
    if a["owner"] != b["owner"]:
        ev("lease-owner-change", "", before=a["owner"], after=b["owner"], data={"epoch": b["epoch"]})
        ctx.link(b["owner"], gid, "lease-owner", now, ref)
    elif a["epoch"] != b["epoch"]:
        ev("lease-epoch-change", "", before=a["epoch"], after=b["epoch"])
    for s in b["sessions"]:
        if s not in a["sessions"]:
            ctx.link(s, gid, "lease", now, ref)
    if a["wake"] != b["wake"]:
        ev("wakeup-registered", "", before=a["wake"], after=b["wake"])
    if a["spec"] != b["spec"]:
        ev("spec-revision-change", "", before=a["spec"], after=b["spec"])
    if a["refusal"] != b["refusal"]:
        ev("stop-refusal-change", "", before=a["refusal"], after=b["refusal"])
    if a["recovery"] != b["recovery"]:
        ev(
            "recovery-change",
            "",
            before=redact(json.dumps(a["recovery"]), 200),
            after=redact(json.dumps(b["recovery"]), 200),
        )
    # items
    for iid, it in b["items"].items():
        old = a["items"].get(iid)
        if old is None:
            ev("item-added", iid, item=iid, after=it)
            continue
        if old["state"] != it["state"]:
            phase = {"blocked": "blocked", "done": "delivered"}.get(it["state"], "")
            if old["state"] == "blocked":
                phase = "unblocked"
            ev(
                "item-state-change",
                iid,
                item=iid,
                before=old["state"],
                after=it["state"],
                phase=phase,
                reason=it["reason"] or it["wait"],
                pr=it["pr"],
                sha=it["head"],
                data={"executor": it["executor"], "attempts": it["attempts"]},
            )
        elif it["state"] == "blocked" and (old["reason"], old["wait"]) != (it["reason"], it["wait"]):
            ev(
                "item-block-reason-change",
                iid,
                item=iid,
                before=old["reason"] or old["wait"],
                after=it["reason"] or it["wait"],
            )
        if old["after"] != it["after"]:
            ev("item-deps-change", iid, item=iid, before=old["after"], after=it["after"])
        if old["criteria"] != it["criteria"]:
            ev("item-criteria-change", iid, item=iid, before=old["criteria"], after=it["criteria"])
        if old["attempts"] != it["attempts"] or old["retries"] != it["retries"]:
            ev(
                "item-attempts-change",
                iid,
                item=iid,
                before=[old["attempts"], old["retries"]],
                after=[it["attempts"], it["retries"]],
            )
        if old["executor"] != it["executor"] and it["executor"]:
            ev("item-executor-change", iid, item=iid, before=old["executor"], after=it["executor"])
        if old["pr"] != it["pr"] and it["pr"]:
            ev("item-pr-change", iid, item=iid, before=old["pr"], after=it["pr"], pr=it["pr"])
        if old["head"] != it["head"] and it["head"]:
            ev("item-head-change", iid, item=iid, before=old["head"], after=it["head"], pr=it["pr"], sha=it["head"])
        if old["scope"] != it["scope"]:
            ev("item-scope-change", iid, item=iid, before=old["scope"], after=it["scope"])
    for iid in a["items"]:
        if iid not in b["items"]:
            ev("item-removed", iid, item=iid, before=a["items"][iid]["state"])
    # acceptance criteria
    for cid, c in b["crit"].items():
        old = a["crit"].get(cid)
        if old is None:
            ev("criterion-added", cid, item=cid.split(":")[0], after=c)
        elif old["state"] != c["state"]:
            ev("criterion-state-change", cid, item=cid.split(":")[0], before=old["state"], after=c["state"])
        elif old["sig"] != c["sig"] or old["superseded"] != c["superseded"]:
            ev("criterion-changed", cid, item=cid.split(":")[0], before=old, after=c)
    for cid in a["crit"]:
        if cid not in b["crit"]:
            ev("criterion-removed", cid, item=cid.split(":")[0])
    # waits
    for wk, w in b["waits"].items():
        old = a["waits"].get(wk)
        if old is not None and old["state"] == w["state"]:
            continue
        is_op = w["kind"] == "operator"
        if old is None:
            ev(
                "wait-opened" if not is_op else "operator-wait-opened",
                wk,
                item=w["item"],
                after=w,
                phase="escalated" if is_op else "",
                reason=w["arg"] if is_op else "",
            )
        else:
            ev(
                "wait-state-change" if not is_op else "operator-wait-state-change",
                wk,
                item=w["item"],
                before=old["state"],
                after=w["state"],
                operator="suspected" if is_op and w["state"] == "satisfied" else "none",
                confidence="inferred" if is_op else "fact",
            )
    for wk in a["waits"]:
        if wk not in b["waits"]:
            ev("wait-removed", wk, item=a["waits"][wk]["item"], before=a["waits"][wk])


def collect_alloc(ctx: Ctx, goals_dir: Path) -> None:
    path = goals_dir / "alloc.json"
    data = read_json(path)
    if not isinstance(data, dict):
        return
    res = data.get("reservations") or []
    cur = {}
    for r in res:
        if isinstance(r, dict):
            rid = str(r.get("id") or r.get("rid") or digest(json.dumps(r, sort_keys=True)))
            cur[rid] = {
                k: r.get(k)
                for k in ("goal", "item", "kind", "ram_mb", "disk_mb", "expires", "session", "pid", "scope")
                if k in r
            }
    prev = ctx.state.get("alloc")
    ctx.state["alloc"] = cur
    if prev is None:
        return
    now = ctx.now()
    for rid, r in cur.items():
        if rid not in prev:
            ctx.ev(
                key=f"reserve|{rid}|{_alloc_seq(data, r, now)}",
                type="reservation-acquired",
                source="alloc",
                ts=now,
                goal=str(r.get("goal") or ""),
                item=str(r.get("item") or ""),
                after=r,
                ref="alloc.json",
            )
    for rid, r in prev.items():
        if rid not in cur:
            ctx.ev(
                key=f"release|{rid}|{_alloc_seq(data, r, now)}",
                type="reservation-released",
                source="alloc",
                ts=now,
                goal=str(r.get("goal") or ""),
                item=str(r.get("item") or ""),
                before=r,
                ref="alloc.json",
            )


# =========================================================================== reconcile log


def collect_reconcile(ctx: Ctx, path: Path, label: str, wanted: list[str]) -> None:
    for line in read_new_lines(ctx, path, f"reconcile:{label}", from_end=False):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if not isinstance(r, dict):
            continue
        goal = str(r.get("goal") or "")
        if wanted and goal not in wanted:
            continue
        ts = float(r.get("time") or 0) or ctx.now()
        sess = str(r.get("session") or "")
        base = digest(line)
        ref = f"{label}#{base}"
        ctx.link(sess, goal, "reconcile-log", ts, ref)
        if "settled" in r:
            failed = r.get("settled") not in ("done", "accepted", "ok")
            ctx.ev(
                key=f"settle|{base}",
                type="executor-settled",
                source="reconcile-log",
                ts=ts,
                goal=goal,
                session=sess,
                item=str(r.get("item") or ""),
                after=r.get("settled"),
                data={"agent": r.get("agent")},
                ref=ref,
                phase="detected" if failed else "",
            )
        if r.get("event") == "subagent-stop":
            ctx.ev(
                key=f"substop|{base}",
                type="subagent-stop",
                source="reconcile-log",
                ts=ts,
                goal=goal,
                session=sess,
                ref=ref,
            )
        if "new" in r:
            ctx.ev(
                key=f"stopdec|{base}",
                type="stop-decision",
                source="reconcile-log",
                ts=ts,
                goal=goal,
                session=sess,
                after=r.get("new"),
                data={"stopped": r.get("stopped"), "closed": r.get("closed")},
                ref=ref,
            )
        if r.get("recovery"):
            ctx.ev(
                key=f"recov|{base}",
                type="recovery-signal",
                source="reconcile-log",
                ts=ts,
                goal=goal,
                session=sess,
                reason=str(r["recovery"]),
                ref=ref,
            )
        for rc in r.get("reclaimed") or []:
            if isinstance(rc, dict):
                rid = str(rc.get("id") or "")
                g, _, it = rid.partition("/")
                ctx.ev(
                    key=f"reclaim|{base}|{rid}",
                    type="reservation-reclaimed",
                    source="reconcile-log",
                    ts=ts,
                    goal=g or goal,
                    item=it,
                    session=sess,
                    reason=str(rc.get("why") or ""),
                    ref=ref,
                )
        if isinstance(r.get("schedule"), dict):
            emit_schedule(ctx, goal, r["schedule"], session=sess, source="reconcile-log", ref=ref)


# =========================================================================== transcripts


def repo_prefixes(main_root: Path) -> list[str]:
    """Claude Code project-dir names of the main checkout and of the worktree base."""

    def enc(p: Path) -> str:
        return re.sub(r"[^A-Za-z0-9]", "-", str(p))

    wt_base = main_root.parent / "_wt" / main_root.name
    return [enc(main_root), enc(wt_base)]


def discover_transcripts(roots: list[Path], prefixes: list[str]) -> list[tuple[Path, str, str | None]]:
    """``(path, session_key, parent_key)``; a subagent's key is its agent id (as used in goal records)."""
    found = []
    for root in roots:
        try:
            dirs = [d for d in root.iterdir() if d.is_dir() and any(d.name.startswith(p) for p in prefixes)]
        except OSError:
            continue
        for d in dirs:
            try:
                for f in d.glob("*.jsonl"):
                    found.append((f, f.stem, None))
                for f in d.glob("*/subagents/agent-*.jsonl"):
                    found.append((f, f.stem[len("agent-") :], f.parent.parent.name))
            except OSError:
                continue
    return found


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                if b.get("type") == "text":
                    parts.append(str(b.get("text") or ""))
                elif b.get("type") == "tool_result":
                    parts.append(_text_of(b.get("content")))
        return "\n".join(parts)
    return ""


def register_session(ctx: Ctx, key: str, parent: str | None, path: Path, ts: float) -> dict:
    sessions = ctx.state.setdefault("sessions", {})
    s = sessions.get(key)
    if s is None:
        s = {"parent": parent or "", "kind": "subagent" if parent else "main", "first": ts}
        if parent:
            meta = read_json(path.with_name(path.stem + ".meta.json")) or {}
            if isinstance(meta, dict):
                s.update(
                    {
                        "agent_type": str(meta.get("agentType") or ""),
                        "model": str(meta.get("model") or ""),
                        "desc": redact(str(meta.get("description") or ""), 120),
                        "tool_use": str(meta.get("toolUseId") or ""),
                        "background": meta.get("requestShape") == "background",
                        "worktree": bool(meta.get("spawnedWithWorktree")),
                    }
                )
                m = ITEM_RE.search(str(meta.get("description") or ""))
                if m:
                    s["item"] = m.group(1)
        sessions[key] = s
        ctx.ev(
            key=f"session-observed|{key}",
            type="session-observed",
            source="transcript",
            ts=ts,
            session=key,
            item=s.get("item", ""),
            after={k: v for k, v in s.items() if k != "first"},
            ref=f"transcript:{path.parent.name if not parent else parent}/{path.name}",
        )
        if parent:
            for g in ctx.state.get("links", {}).get(parent, []):
                ctx.link(key, g, "parent", ts)
    return s


def tx_cursor(path: Path) -> str:
    """Cursor per file: one session can have transcripts under several project dirs (resume, worktree)."""
    return f"tx:{path.stem[:48]}:{digest(str(path).lower())[:10]}"


def collect_transcript(ctx: Ctx, path: Path, key: str, parent: str | None, *, from_end: bool) -> None:
    lines = read_new_lines(ctx, path, tx_cursor(path), from_end=from_end)
    if not lines:
        return
    pend = ctx.state.setdefault("pending_tools", {})
    sess = None
    for line in lines:
        head = line[:200]
        if any(t in head for t in _SKIP_TYPES):
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if not isinstance(r, dict):
            continue
        ts = parse_iso(str(r.get("timestamp") or "")) or ctx.now()
        if sess is None:
            sess = register_session(ctx, key, parent, path, ts)
        sess["last"] = ts
        typ = r.get("type")
        ref = f"tx:{key}:{r.get('uuid') or digest(line)}"
        if typ == "assistant":
            _assistant(ctx, r, key, ts, ref, pend, is_sub=bool(parent))
        elif typ == "user":
            _user(ctx, r, key, ts, ref, pend, is_sub=bool(parent))
        elif typ == "system" and r.get("subtype") == "compact_boundary":
            cm = r.get("compactMetadata") or {}
            ctx.ev(
                key=f"compact|{key}|{r.get('uuid')}",
                type="compaction",
                source="transcript",
                ts=ts,
                session=key,
                data={k: cm.get(k) for k in ("trigger", "preTokens", "postTokens", "durationMs")},
                ref=ref,
            )
        elif typ == "pr-link" and r.get("prNumber"):
            ctx.ev(
                key=f"prlink|{key}|{r.get('prNumber')}",
                type="pr-linked",
                source="transcript",
                ts=ts,
                session=key,
                pr=str(r.get("prNumber")),
                ref=ref,
            )
    # bound the pending tool table (tool results normally follow within the same chunk)
    if len(pend) > 2000:
        for k in sorted(pend, key=lambda x: pend[x].get("t", 0))[:-1000]:
            pend.pop(k, None)


def _assistant(ctx: Ctx, r: dict, key: str, ts: float, ref: str, pend: dict, *, is_sub: bool) -> None:
    msg = r.get("message") or {}
    model = str(msg.get("model") or "")
    usage = msg.get("usage")
    mid = str(msg.get("id") or "")
    if isinstance(usage, dict) and mid and model != "<synthetic>":
        cc = usage.get("cache_creation") or {}
        total_w = int(usage.get("cache_creation_input_tokens") or 0)
        w1 = int(cc.get("ephemeral_1h_input_tokens") or 0)
        w5 = int(cc.get("ephemeral_5m_input_tokens") or 0)
        if w1 + w5 != total_w:
            w5 = max(total_w - w1, 0)
        row = {
            "s": key,
            "m": mid,
            "t": round(ts, 3),
            "model": model,
            "in": int(usage.get("input_tokens") or 0),
            "cr": int(usage.get("cache_read_input_tokens") or 0),
            "w5": w5,
            "w1": w1,
            "out": int(usage.get("output_tokens") or 0),
            "th": int((usage.get("output_tokens_details") or {}).get("thinking_tokens") or 0),
        }
        row["k"] = digest(key, mid, row["in"], row["cr"], row["w5"], row["w1"], row["out"])
        ctx.tokens.append(row)
    content = msg.get("content")
    if not isinstance(content, list):
        return
    for b in content:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "tool_use":
            _tool_use(ctx, b, key, ts, ref, pend)
        elif b.get("type") == "text":
            text = str(b.get("text") or "")
            for m in ESCALATION_RE.finditer(text):
                ctx.ev(
                    key=f"esc|{key}|{digest(m.group(0))}|{r.get('uuid')}",
                    type="escalation",
                    source="transcript",
                    ts=ts,
                    session=key,
                    item=_item_in(text),
                    reason=(m.group(1) or "") + ":" + m.group(2),
                    phase="escalated",
                    data={"kind": m.group(1) or "", "subagent": is_sub},
                    ref=ref,
                    confidence="inferred",  # a text pattern, not a structured record
                )
            if is_sub:
                for m in HANDBACK_RE.finditer(text):
                    if m.group(1) == "BLOCKED":
                        ctx.ev(
                            key=f"subblk|{key}|{r.get('uuid')}",
                            type="executor-blocked",
                            source="transcript",
                            ts=ts,
                            session=key,
                            item=_item_in(text),
                            reason=m.group(2),
                            phase="detected",
                            ref=ref,
                        )
            elif msg.get("stop_reason") == "end_turn":
                tail = text.strip()[-400:]
                if tail.endswith("?"):
                    ctx.ev(
                        key=f"ask|{key}|{r.get('uuid')}",
                        type="question-to-operator",
                        source="transcript",
                        ts=ts,
                        session=key,
                        reason=tail.splitlines()[-1] if tail else "",
                        confidence="inferred",
                        phase="escalated",
                        ref=ref,
                    )
                if MANUAL_MERGE_RE.search(text):
                    ctx.ev(
                        key=f"mmerge|{key}|{r.get('uuid')}",
                        type="manual-merge-request",
                        source="transcript",
                        ts=ts,
                        session=key,
                        reason=MANUAL_MERGE_RE.search(text).group(0),
                        confidence="inferred",
                        phase="escalated",
                        ref=ref,
                    )
                if REFUSAL_RE.search(text):
                    ctx.ev(
                        key=f"refuse|{key}|{r.get('uuid')}",
                        type="refusal-candidate",
                        source="transcript",
                        ts=ts,
                        session=key,
                        reason=redact(text[max(0, REFUSAL_RE.search(text).start() - 40) :], 200),
                        confidence="inferred",
                        ref=ref,
                    )


def _item_in(text: str) -> str:
    m = ITEM_RE.search(text or "")
    return m.group(1) if m else ""


def _tool_use(ctx: Ctx, b: dict, key: str, ts: float, ref: str, pend: dict) -> None:
    name = str(b.get("name") or "")
    inp = b.get("input") if isinstance(b.get("input"), dict) else {}
    tid = str(b.get("id") or "")
    if name in ("Agent", "Task"):
        desc = str(inp.get("description") or "")
        ctx.ev(
            key=f"spawn|{tid}",
            type="executor-spawned",
            source="transcript",
            ts=ts,
            session=key,
            item=_item_in(desc) or _item_in(str(inp.get("prompt") or "")[:400]),
            data={
                "subagent_type": inp.get("subagent_type") or "",
                "model": inp.get("model") or "",
                "background": bool(inp.get("run_in_background")),
                "isolation": inp.get("isolation") or "",
                "desc": redact(desc, 120),
                "tool_use": tid,
            },
            ref=ref,
        )
    elif name == "AskUserQuestion":
        qs = inp.get("questions") or []
        q = qs[0].get("question") if qs and isinstance(qs[0], dict) else ""
        ctx.ev(
            key=f"askq|{tid}",
            type="approval-request",
            source="transcript",
            ts=ts,
            session=key,
            reason=str(q or ""),
            phase="escalated",
            data={"tool": name},
            ref=ref,
        )
    elif name == "ExitPlanMode":
        ctx.ev(
            key=f"plan|{tid}",
            type="approval-request",
            source="transcript",
            ts=ts,
            session=key,
            reason="plan approval",
            phase="escalated",
            data={"tool": name},
            ref=ref,
        )
    elif name in ("SendMessage",) or name.endswith("__send_message"):
        ctx.ev(
            key=f"msg|{tid}",
            type="message-sent",
            source="transcript",
            ts=ts,
            session=key,
            data={"to": str(inp.get("to") or inp.get("session_id") or "")[:80]},
            ref=ref,
        )
    elif name.endswith("__start_session"):
        ctx.ev(
            key=f"startsess|{tid}",
            type="session-start-request",
            source="transcript",
            ts=ts,
            session=key,
            data={"initiation": inp.get("initiation") or "", "title": redact(str(inp.get("title") or ""), 80)},
            ref=ref,
        )
    elif name in ("Bash", "PowerShell"):
        cmd = str(inp.get("command") or "")
        if "igx_gov merge" in cmd or 'igx_gov" merge' in cmd or " agent_merge" in cmd:
            m = re.search(r"--pr\s+(\d+)|merge\s+(\d+)", cmd)
            pr = (m.group(1) or m.group(2)) if m else ""
            pend[tid] = {"kind": "publish", "pr": pr, "t": ts}
            ctx.ev(key=f"pub|{tid}", type="publish-attempt", source="transcript", ts=ts, session=key, pr=pr, ref=ref)
        elif "gh pr create" in cmd:
            pend[tid] = {"kind": "prcreate", "t": ts}
        elif "gh pr merge" in cmd:
            m = re.search(r"gh pr merge\s+(\d+)", cmd)
            ctx.ev(
                key=f"ghmerge|{tid}",
                type="direct-merge-attempt",
                source="transcript",
                ts=ts,
                session=key,
                pr=m.group(1) if m else "",
                ref=ref,
            )
        for m in GOAL_CMD_RE.finditer(cmd):
            verb, goal = m.group(1), m.group(2)
            opts = {o.group(1): redact(o.group(2).strip("\"'"), 160) for o in OPT_RE.finditer(cmd[m.end() :][:1200])}
            pend[tid] = pend.get(tid) or {"kind": "goal", "t": ts}
            ctx.link(key, goal, "goal-command", ts, ref)
            ctx.ev(
                key=f"goalcmd|{tid}|{m.start()}",
                type="goal-command",
                source="transcript",
                ts=ts,
                session=key,
                goal=goal,
                item=opts.get("id", ""),
                after=verb,
                data=opts,
                phase="intervention" if verb in ("resume",) else "",
                ref=ref,
            )


def _user(ctx: Ctx, r: dict, key: str, ts: float, ref: str, pend: dict, *, is_sub: bool) -> None:
    msg = r.get("message") or {}
    content = msg.get("content")
    origin = r.get("origin") if isinstance(r.get("origin"), dict) else {}
    okind = origin.get("kind") or r.get("turnOrigin") or ""
    uuid = r.get("uuid") or ""
    # permission decisions and denials (operator clicks are the only non-config/non-hook source)
    pdec = r.get("permissionDecision")
    if isinstance(pdec, dict):
        src, dec = pdec.get("source"), pdec.get("decision")
        if src not in ("config", "hook", None):
            ctx.ev(
                key=f"perm|{uuid}",
                type="permission-decision",
                source="transcript",
                ts=ts,
                session=key,
                after=dec,
                reason=str(src),
                operator="confirmed",
                phase="intervention",
                ref=ref,
            )
        elif dec == "reject":
            ctx.ev(
                key=f"permrej|{uuid}",
                type="hook-refusal" if src == "hook" else "permission-denied",
                source="transcript",
                ts=ts,
                session=key,
                reason=str(r.get("toolDenialKind") or src),
                ref=ref,
                data={"subagent": is_sub},
            )
    denial = r.get("toolDenialKind")
    if denial == "user-rejected":
        ctx.ev(
            key=f"userrej|{uuid}",
            type="permission-decision",
            source="transcript",
            ts=ts,
            session=key,
            after="reject",
            reason=denial,
            operator="confirmed",
            phase="intervention",
            ref=ref,
        )
    # tool results of correlated tool uses
    if isinstance(content, list):
        for b in content:
            if not isinstance(b, dict) or b.get("type") != "tool_result":
                continue
            tid = str(b.get("tool_use_id") or "")
            p = pend.pop(tid, None)
            if not p:
                continue
            text = _text_of(b.get("content"))
            m = EXIT_RE.search(text[:200])
            code = int(m.group(1)) if m else (1 if b.get("is_error") else 0)
            if p["kind"] == "publish":
                ctx.ev(
                    key=f"pubres|{tid}",
                    type="publish-result",
                    source="transcript",
                    ts=ts,
                    session=key,
                    pr=p.get("pr", ""),
                    after=code,
                    reason=_publish_reason(text) if code else "",
                    phase="detected" if code else "",
                    data={"exit": code},
                    ref=ref,
                )
            elif p["kind"] == "prcreate":
                pm = PR_URL_RE.search(text)
                if pm:
                    ctx.ev(
                        key=f"prcreate|{tid}",
                        type="pr-created",
                        source="transcript",
                        ts=ts,
                        session=key,
                        pr=pm.group(1),
                        ref=ref,
                    )
            elif p["kind"] == "goal" and code:
                ctx.ev(
                    key=f"goalcmdfail|{tid}",
                    type="goal-command-refused",
                    source="transcript",
                    ts=ts,
                    session=key,
                    after=code,
                    reason=redact(text, 240),
                    ref=ref,
                )
    text = _text_of(content)
    if not text:
        return
    if r.get("isMeta") and text.startswith("Stop hook feedback"):
        for g in set(GOAL_TAG_RE.findall(text)):
            ctx.link(key, g, "stop-hook", ts, ref)
        ctx.ev(
            key=f"hookdir|{uuid}",
            type="stop-hook-directive",
            source="transcript",
            ts=ts,
            session=key,
            goal=(GOAL_TAG_RE.findall(text) or [""])[0],
            reason=redact(text[len("Stop hook feedback:") :], 300),
            ref=ref,
        )
        return
    if okind == "auto-continuation" or okind == "auto_continuation":
        if text.startswith("Permission granted"):
            ctx.ev(
                key=f"grant|{uuid}",
                type="permission-decision",
                source="transcript",
                ts=ts,
                session=key,
                after="accept",
                reason="permission granted (auto-continuation)",
                operator="confirmed",
                confidence="inferred",
                phase="intervention",
                ref=ref,
            )
        return
    if okind == "peer":
        frm = str(origin.get("from") or "")
        if "[Subagent hand-back]" in text:
            m = HANDBACK_RE.search(text)
            status = m.group(1) if m else "UNKNOWN"
            ctx.ev(
                key=f"handback|{uuid}",
                type="executor-handback",
                source="transcript",
                ts=ts,
                session=key,
                item=_item_in(text),
                after=status,
                reason=m.group(2) if m else "",
                phase="detected" if status == "BLOCKED" else "",
                data={"agent": frm},
                ref=ref,
            )
        else:
            ctx.ev(
                key=f"peermsg|{uuid}",
                type="peer-message",
                source="transcript",
                ts=ts,
                session=key,
                data={"from": frm[:80]},
                reason=redact(text, 160),
                ref=ref,
            )
        return
    if okind in ("task-notification", "task_notification") or text.startswith("<task-notification>"):
        tid = TASK_ID_RE.search(text)
        st = TASK_STATUS_RE.search(text)
        ctx.ev(
            key=f"tasknote|{key}|{tid.group(1) if tid else uuid}|{st.group(1) if st else ''}",
            type="executor-finished",
            source="transcript",
            ts=ts,
            session=key,
            after=st.group(1) if st else "unknown",
            data={"agent": tid.group(1) if tid else ""},
            phase="detected" if st and st.group(1) not in ("completed",) else "",
            ref=ref,
        )
        return
    if okind == "human" and not is_sub:
        if SUMMARY_RE.search(text[:600]):
            return  # compaction summary (possibly behind an app notice), not an operator act
        own = APP_BLOCK_RE.sub("", text).strip()
        if not own:  # only app-injected blocks (session notes, reminders): not an operator act
            ctx.ev(
                key=f"appnote|{uuid}",
                type="app-notice",
                source="transcript",
                ts=ts,
                session=key,
                reason=redact(re.sub(r"</?[a-z-]+>", " ", text), 200),
                ref=ref,
            )
            return
        cmd = CMD_NAME_RE.search(text)
        if cmd:
            args = CMD_ARGS_RE.search(text)
            a = (args.group(1) if args else "").strip()
            kind = "operator-resume" if "resume" in a or "run-plan" in cmd.group(1) and not a else "operator-command"
            if a.startswith("stop"):
                kind = "operator-stop"
            ctx.ev(
                key=f"opcmd|{uuid}",
                type=kind,
                source="transcript",
                ts=ts,
                session=key,
                reason=f"{cmd.group(1)} {a}".strip(),
                operator="confirmed",
                phase="intervention",
                ref=ref,
            )
            return
        ctx.ev(
            key=f"opmsg|{uuid}",
            type="operator-message",
            source="transcript",
            ts=ts,
            session=key,
            reason=own,
            operator="confirmed",
            phase="intervention",
            data={"chars": len(own), "goal_hint": [g for g in GOAL_TAG_RE.findall(text)]},
            ref=ref,
        )


def _publish_reason(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if any(w in s for w in ("REFUS", "refus", "ESCALATION", "denied", "FAIL", "blocked", "exit 2", "exit 3")):
            return redact(s, 240)
    return redact(text.strip().splitlines()[-1], 240) if text.strip() else ""


# =========================================================================== desktop registry + processes


def desktop_profiles() -> list[Path]:
    local = os.environ.get("LOCALAPPDATA", "").strip()
    if not local:
        return []
    try:
        return sorted(p for p in (Path(local) / "ClaudeDesktopProfiles").iterdir() if p.is_dir())
    except OSError:
        return []


def collect_registry(ctx: Ctx, profiles: list[Path]) -> None:
    reg = ctx.state.setdefault("registry", {})
    for prof in profiles:
        base = prof / "desktop" / "claude-code-sessions"
        try:
            files = list(base.glob("*/*/local_*.json"))
        except OSError:
            continue
        for f in files:
            try:
                mt = f.stat().st_mtime_ns
            except OSError:
                continue
            prev = reg.get(f.stem)
            if prev and prev.get("mt") == mt:
                continue
            d = read_json(f)
            if not isinstance(d, dict):
                continue
            pts = d.get("postTurnSummary") if isinstance(d.get("postTurnSummary"), dict) else {}
            cur = {
                "mt": mt,
                "cli": str(d.get("cliSessionId") or ""),
                "title": redact(str(d.get("title") or ""), 80),
                "archived": bool(d.get("isArchived")),
                "awaiting": bool(d.get("interruptedAwaitingPerson")),
                "needs": redact(str(pts.get("needs_action") or ""), 160),
                "status": str(pts.get("status_category") or ""),
                "prs": sorted(
                    {
                        int(p.get("prNumber"))
                        for p in d.get("prs") or []
                        if isinstance(p, dict) and str(p.get("prNumber") or "").isdigit()
                    }
                ),
                "perm": str(d.get("permissionMode") or ""),
            }
            reg[f.stem] = cur
            ts = (d.get("lastActivityAt") or d.get("createdAt") or ctx.now() * 1000) / 1000.0
            local_id = f.stem
            # local_ ids in a goal lease resolve to the CLI session id
            for gid, goals in list(ctx.state.get("links", {}).items()):
                if gid == local_id and cur["cli"]:
                    for g in goals:
                        ctx.link(cur["cli"], g, "desktop-registry", ts, f"registry:{local_id}")
            if prev is None:
                if not ctx.state.get("registry_baselined"):
                    continue
                ctx.ev(
                    key=f"desk|{local_id}",
                    type="desktop-session-created",
                    source="desktop-registry",
                    ts=ts,
                    session=cur["cli"],
                    after={k: cur[k] for k in ("title", "perm")},
                    data={"local": local_id},
                    ref=f"registry:{local_id}",
                )
                continue
            if cur["awaiting"] != prev.get("awaiting") or (cur["needs"] and cur["needs"] != prev.get("needs")):
                ctx.ev(
                    key=f"await|{local_id}|{mt}",
                    type="awaiting-operator",
                    source="desktop-registry",
                    ts=ts,
                    session=cur["cli"],
                    before=prev.get("awaiting"),
                    after=cur["awaiting"],
                    reason=cur["needs"],
                    phase="escalated" if cur["awaiting"] or cur["needs"] else "",
                    data={"local": local_id},
                    ref=f"registry:{local_id}",
                )
    ctx.state["registry_baselined"] = True


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            ok = k.GetExitCodeProcess(h, ctypes.byref(code))
            return bool(ok) and code.value == 259
        finally:
            k.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def collect_processes(ctx: Ctx, profiles: list[Path]) -> int:
    """Live Claude Code session processes (``code/sessions/<pid>.json``; never the ``.key`` files)."""
    procs = ctx.state.setdefault("procs", {})
    seen = {}
    for prof in profiles:
        base = prof / "code" / "sessions"
        try:
            files = list(base.glob("*.json"))
        except OSError:
            continue
        for f in files:
            if not f.stem.isdigit():
                continue
            pid = int(f.stem)
            if not _pid_alive(pid):
                continue
            d = read_json(f)
            if not isinstance(d, dict):
                continue
            k = f"{pid}:{d.get('sessionId')}"
            seen[k] = {
                "pid": pid,
                "session": str(d.get("sessionId") or ""),
                "kind": str(d.get("kind") or ""),
                "entry": str(d.get("entrypoint") or ""),
                "host": str(d.get("hostSessionId") or ""),
                "started": (d.get("startedAt") or 0) / 1000.0,
            }
    now = ctx.now()
    first = not ctx.state.get("procs_baselined")
    for k, p in seen.items():
        if k not in procs and not first:
            ctx.ev(
                key=f"proc-start|{k}",
                type="session-process-start",
                source="process",
                ts=p["started"] or now,
                session=p["session"],
                data={"kind": p["kind"], "entry": p["entry"], "local": p["host"]},
                ref=f"sessions/{p['pid']}.json",
            )
        if p["host"]:
            for g in ctx.state.get("links", {}).get(p["host"], []):
                ctx.link(p["session"], g, "desktop-registry", now)
    for k, p in procs.items():
        if k not in seen:
            ctx.ev(
                key=f"proc-end|{k}",
                type="session-process-end",
                source="process",
                ts=now,
                session=p["session"],
                data={"kind": p["kind"]},
                ref=f"sessions/{p['pid']}.json",
            )
    ctx.state["procs"] = seen
    ctx.state["procs_baselined"] = True
    return len(seen)


# =========================================================================== worktree ledger


def collect_worktree_ledger(ctx: Ctx, path: Path, *, from_end: bool) -> None:
    for line in read_new_lines(ctx, path, "wt-ledger", from_end=from_end):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if not isinstance(r, dict):
            continue
        ts = parse_iso(str(r.get("at") or "")) or ctx.now()
        ctx.ev(
            key=f"wt|{digest(line)}",
            type=f"worktree-{r.get('event') or 'event'}",
            source="worktree-ledger",
            ts=ts,
            data={"branch": str(r.get("branch") or ""), "freed": r.get("freed_bytes")},
            sha=str(r.get("head") or ""),
            ref="igx-worktree-ledger.jsonl",
        )


# =========================================================================== GitHub (read-only)

GH_FIELDS = (
    "number,state,headRefOid,headRefName,createdAt,mergedAt,closedAt,isDraft,"
    "reviewDecision,statusCheckRollup,reviews,mergedBy"
)


def gh_pr_list(cwd: Path, limit: int) -> list[dict] | None:
    try:
        out = subprocess.run(
            ["gh", "pr", "list", "--state", "all", "--limit", str(limit), "--json", GH_FIELDS],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=60,
            encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    try:
        data = json.loads(out.stdout)
    except ValueError:
        return None
    return data if isinstance(data, list) else None


def _ci(rollup: Any) -> str:
    if not isinstance(rollup, list) or not rollup:
        return "none"
    states = set()
    for c in rollup:
        if not isinstance(c, dict):
            continue
        v = (c.get("conclusion") or c.get("state") or c.get("status") or "").upper()
        states.add(v)
    if states & {"FAILURE", "ERROR", "TIMED_OUT", "CANCELLED", "ACTION_REQUIRED"}:
        return "failure"
    if states & {"PENDING", "IN_PROGRESS", "QUEUED", "EXPECTED", "WAITING", ""}:
        return "pending"
    return "success"


def collect_github(ctx: Ctx, prs: list[dict]) -> None:
    gh = ctx.state.setdefault("gh", {})
    first = not ctx.state.get("gh_baselined")
    for p in prs:
        n = str(p.get("number") or "")
        if not n:
            continue
        cur = {
            "state": p.get("state"),
            "head": p.get("headRefOid") or "",
            "ci": _ci(p.get("statusCheckRollup")),
            "review": p.get("reviewDecision") or "",
            "reviews": len(p.get("reviews") or []),
            "merged": p.get("mergedAt") or "",
            "branch": str(p.get("headRefName") or "")[:80],
        }
        prev = gh.get(n)
        gh[n] = cur
        created = parse_iso(str(p.get("createdAt") or "")) or ctx.now()
        if prev is None:
            if first and not ctx.historical:
                continue  # LIVE baseline: existing PRs are state, not events
            ctx.ev(
                key=f"gh-created|{n}",
                type="pr-observed",
                source="github",
                ts=created,
                pr=n,
                sha=cur["head"],
                after={k: cur[k] for k in ("state", "ci", "branch")},
                ref=f"gh:pr/{n}",
            )
            prev = {"state": "OPEN", "head": cur["head"], "ci": "none", "review": "", "reviews": 0, "merged": ""}
            if ctx.historical:
                prev["ci"] = cur["ci"]
        now = ctx.now()
        if cur["head"] != prev.get("head"):
            ctx.ev(
                key=f"gh-head|{n}|{cur['head']}",
                type="pr-head-change",
                source="github",
                ts=now,
                pr=n,
                sha=cur["head"],
                before=prev.get("head"),
                after=cur["head"],
                ref=f"gh:pr/{n}",
            )
        if cur["ci"] != prev.get("ci"):
            ctx.ev(
                key=f"gh-ci|{n}|{cur['head']}|{cur['ci']}",
                type="pr-ci-change",
                source="github",
                ts=now,
                pr=n,
                sha=cur["head"],
                before=prev.get("ci"),
                after=cur["ci"],
                ref=f"gh:pr/{n}",
            )
        if cur["reviews"] != prev.get("reviews") or cur["review"] != prev.get("review"):
            ctx.ev(
                key=f"gh-rev|{n}|{cur['reviews']}|{cur['review']}",
                type="pr-review-change",
                source="github",
                ts=now,
                pr=n,
                before=[prev.get("reviews"), prev.get("review")],
                after=[cur["reviews"], cur["review"]],
                ref=f"gh:pr/{n}",
            )
        if cur["merged"] and not prev.get("merged"):
            mt = parse_iso(cur["merged"]) or now
            ctx.ev(
                key=f"gh-merged|{n}",
                type="pr-merged",
                source="github",
                ts=mt,
                pr=n,
                sha=cur["head"],
                operator="unknown",
                confidence="fact",
                data={"merged_by_account": str((p.get("mergedBy") or {}).get("login") or "")},
                ref=f"gh:pr/{n}",
            )
        elif cur["state"] == "CLOSED" and prev.get("state") != "CLOSED":
            ct = parse_iso(str(p.get("closedAt") or "")) or now
            ctx.ev(key=f"gh-closed|{n}", type="pr-closed", source="github", ts=ct, pr=n, ref=f"gh:pr/{n}")
    ctx.state["gh_baselined"] = True


# =========================================================================== system resources


def resources(disk_path: Path) -> dict:
    import shutil  # noqa: PLC0415

    out: dict[str, Any] = {"cpus": os.cpu_count()}
    try:
        out["disk_free_gb"] = round(shutil.disk_usage(str(disk_path)).free / 2**30, 2)
    except OSError:
        out["disk_free_gb"] = None
    out.update(_memory())
    return out


def _memory() -> dict:
    if sys.platform != "win32":
        return {"ram_free_gb": None}
    import ctypes  # noqa: PLC0415

    class MS(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    ms = MS()
    ms.dwLength = ctypes.sizeof(MS)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        return {"ram_free_gb": None}
    return {
        "ram_free_gb": round(ms.ullAvailPhys / 2**30, 2),
        "ram_total_gb": round(ms.ullTotalPhys / 2**30, 2),
        "mem_load_pct": ms.dwMemoryLoad,
    }


def own_overhead() -> dict:
    """CPU seconds and resident memory of the observer process itself."""
    out: dict[str, Any] = {"cpu_s": round(time.process_time(), 3)}
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415
        from ctypes import wintypes  # noqa: PLC0415

        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        psapi = ctypes.WinDLL("psapi")
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            out["rss_mb"] = round(pmc.WorkingSetSize / 2**20, 1)
            out["peak_rss_mb"] = round(pmc.PeakWorkingSetSize / 2**20, 1)
    else:
        try:
            import resource  # noqa: PLC0415

            out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        except ImportError:
            pass
    return out
