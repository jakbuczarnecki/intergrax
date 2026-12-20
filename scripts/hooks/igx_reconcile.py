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

Work-conserving dispatch: every ready item whose dependencies are ``done`` and whose scope is free is chosen, up to the
free executor slots (``Probes.slots``; ``None`` = unbounded). A ``continue`` decision is refused by key (progress digest
plus the fill set): a new key always refuses, an unchanged key refuses at most ``REFUSAL_LIMIT`` times per
``REFUSAL_RESET`` seconds, so a session that cannot act is never trapped and one that idles is asked again.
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
REFUSAL_LIMIT = 2  # refusals of one unchanged key (``stop_hook_active`` included) before the stop is allowed
REFUSAL_RESET = 600.0  # an unchanged key is refused again after this long (a wake-up turn that idles is asked again)
LOG = Path(".tmp") / "session" / "autonomy" / "shadow-reconcile.jsonl"


@dataclass
class Probes:
    now: float
    pid_alive: Callable[[int], bool] = goal.pid_alive
    wait: Callable[[str, str], str] = lambda kind, arg: "live"  # noqa: E731 - satisfied | live | dead
    reservable: Callable[[dict], bool] = lambda item: True  # noqa: E731
    evidence_valid: Callable[[dict], bool] = goal.evidence_valid
    refresh_remote: Callable[[], bool] = lambda: False  # noqa: E731 - refresh origin/development once; True if it ran
    slots: int | None = None  # free executor slots of the owning session (None: unbounded)
    held: Callable[[str], bool] = lambda rid: True  # noqa: E731 - reservation ``goal/item`` still in the table
    # the state of what a wait names (``pr:<n>[@sha]``, ``sha:<sha>``): satisfied | live | dead; live when unknown
    ref_state: Callable[[str, str], str] = lambda kind, ref: "live"  # noqa: E731
    # before an escalation: drop cached wait answers once; True when the frontier must be read again
    refresh_waits: Callable[[], bool] = lambda: False  # noqa: E731
    # an item of another goal's record (``goal``, ``task``), read-only; None when the goal or task is unknown
    goal_item: Callable[[str, str], dict | None] = lambda g, t: None  # noqa: E731


@dataclass
class Decision:
    outcome: str
    reason: str = ""
    items: list[str] = field(default_factory=list)
    waits: list[str] = field(default_factory=list)
    derive: list[str] = field(default_factory=list)
    escalation: str = ""
    digest: str = ""
    refuse: bool = False  # a stop is refused for ``continue`` on a new key, or an unchanged key within its bound
    stalled: bool = False  # refusal withheld: the unchanged key reached its bound
    wake: bool = False  # one wake-up must be registered (none stored yet)
    actions: list[dict] = field(default_factory=list)  # item state changes the caller may apply
    accept: list[str] = field(default_factory=list)  # delivered items the orchestrator still verifies and accepts
    key: str = ""  # refusal key: progress digest plus the fill set
    schedule: dict = field(default_factory=dict)  # deterministic scheduling diagnostics


def progress(rec: dict) -> str:
    state = [
        [[i["id"], i["state"], i.get("attempts", 0), i.get("input"), i.get("head")] for i in rec["items"]],
        [[w["key"], w.get("state"), w.get("text")] for w in rec["waits"]],
        [[c["id"], c["state"]] for c in rec["acceptance"]],
        bool(rec["stopped"]),
        len(rec["tests"]),
    ]
    return hashlib.sha1(json.dumps(state).encode()).hexdigest()[:16]  # noqa: S324


def refusal_key(dig: str, items: list[str], accept: list[str], derive: list[str]) -> str:
    raw = json.dumps([dig, sorted(items), sorted(accept), sorted(derive)])
    return hashlib.sha1(raw.encode()).hexdigest()[:16]  # noqa: S324


def should_refuse(rec: dict, key: str, now: float) -> bool:
    """A new key refuses; an unchanged key refuses up to ``REFUSAL_LIMIT`` times, again after ``REFUSAL_RESET``."""
    prior = rec.get("refusal") or {}
    if prior.get("key") != key:
        return True
    return int(prior.get("count") or 0) < REFUSAL_LIMIT or now - float(prior.get("at") or 0) >= REFUSAL_RESET


def record_refusal(rec: dict, decision: Decision, now: float) -> None:
    """Store the refusal of this stop. Digest and key are of the state AFTER the applied actions: our own requeue of
    a dead producer must not count as progress of the next stop."""
    dig = progress(rec)
    key = refusal_key(dig, decision.items, decision.accept, decision.derive) if decision.key else ""
    prior = rec.get("refusal") or {}
    same = bool(key) and prior.get("key") == key and now - float(prior.get("at") or 0) < REFUSAL_RESET
    rec["refusal"] = {
        "digest": dig,
        "key": key,
        "count": int(prior.get("count") or 0) + 1 if same else 1,
        "at": float(prior.get("at") or now) if same else now,
    }


OPERATOR_MERGE = re.compile(r"PR\s*#?(\d+)\s*@\s*([0-9a-f]{7,40})", re.IGNORECASE)  # "operator PR <n> @ <sha>"


def wait_target(w: dict) -> str:
    """What a wait names for the probes: its recorded ``ref``, else the one its text or argument names (waits
    recorded before refs existed), ``pr:<n>`` for ``pr-merged <n>``; ``""``: nothing to verify."""
    arg = str(w.get("arg") or "")
    if w.get("kind") == "operator":  # a decision: only its recorded ref, or a merge of exactly the head it names
        m = OPERATOR_MERGE.fullmatch(arg.strip())
        return str(w.get("ref") or "") or (f"pr:{m.group(1)}@{m.group(2)}" if m else "")
    return str(w.get("ref") or "") or goal.probe_ref(str(w.get("kind")), arg, str(w.get("text") or ""))


def wait_verifiable(w: dict) -> bool:
    """Something can answer the wait: a reservation, a producer, or a ref its kind's probe reads (``ref_verifiable``;
    an Operator decision, an ``item`` or ``resources`` wait always). A technical wait without one never answers."""
    return bool(w.get("release") or w.get("producer")) or goal.ref_verifiable(str(w.get("kind")), wait_target(w))


def handed_back(it: dict) -> bool:
    """The item's last executor handed back DONE: its result exists until another executor runs it."""
    back = it.get("handed_back") or {}
    return bool(back.get("agent")) and back.get("agent") == (it.get("settled_by") or {}).get("agent")


PROBED = ("pr-merged", "checks", "task", "operator")  # an ``item`` wait needs that item done, never a merge
LOST_RESULT = ("without a hand-back", "dead-wait", "satisfied-wait", "dead-producer", "ineffective-retry")


def operator_held(rec: dict, item: str, wait: str = "") -> str:
    """The key of a live Operator wait of the item other than ``wait`` (the one just resolved), or ``""``: while it
    holds, no result of the item is accepted and the item is not dispatched again."""
    live = (w for w in rec["waits"] if w.get("item") == item and w.get("key") != wait and w.get("state") == "live")
    return next((str(w["key"]) for w in live if w["kind"] == "operator"), "")


def recovery_hold(rec: dict, it: dict, wait: str = "") -> str:
    """Why no recovery path (a merged result, a changed input, a re-diagnosis) may move a failed or blocked item:
    the Operator stopped its step (``held``), an executor still produces it, or a live Operator wait of the item
    other than ``wait`` holds it. ``""``: it may move; its dependencies are then checked by the dispatch."""
    if it.get("held"):
        return "held"
    if it.get("producer"):
        return "producer"
    return operator_held(rec, it["id"], wait)


def merged_result(rec: dict, it: dict, probes: Probes, wait: str = "") -> str:
    """The PR an item records as its delivery (``pr`` at ``head``, set by the orchestrator) is merged although the
    item failed or is blocked only for a lost hand-back, a dead wait or producer, or retries: that result exists, so
    it is offered for acceptance (``delivered``), not implemented again and never closed by the merge alone (a
    rejected wait, a PR closed or replaced, still requeues: the decision it waited for went the other way).
    Returns ``"PR <n>"`` or ``""``; a BLOCKED hand-back, a held step or another live Operator wait of the item (not
    ``wait``, the one just resolved) is kept."""
    pr = str(it.get("pr") or "")
    if not pr.isdigit() or recovery_hold(rec, it, wait):
        return ""
    if not any(w in str(it.get("reason") or "") for w in LOST_RESULT) or "handed back BLOCKED" in str(it["reason"]):
        return ""
    return f"PR {pr}" if result_state(it, probes) == "satisfied" else ""


def result_state(it: dict, probes: Probes) -> str:
    """The probed state of the PR an item records as its result (``pr`` at ``head``): ``satisfied`` once merged,
    ``""`` when it records none."""
    pr, head = str(it.get("pr") or ""), str(it.get("head") or "")
    if not pr.isdigit():
        return ""
    ref = f"pr:{pr}@{head}" if re.fullmatch(r"[0-9a-f]{7,40}", head) else f"pr:{pr}"
    return probes.ref_state("pr-merged", ref)


def recover_hand_back(rec: dict, it: dict, agent: str, word: str, now: float) -> bool:
    """A ``DONE`` of the executor that was last settled on ``it`` as failed (no hand-back seen: its turn ended on a
    wait, its notification was lost, the session restarted) makes the item ``delivered``: the orchestrator verifies
    and accepts it as any other. Attempts, retry counter and the earlier reason stay; an item another executor runs,
    a held step, one a live Operator wait holds (``recovery_hold``) or one already delivered or done is not touched."""
    if word != "DONE" or it["state"] not in ("failed", "blocked", "ready") or recovery_hold(rec, it):
        return False
    if (it.get("settled_by") or {}).get("agent") != agent or handed_back(it):
        return False
    if it["state"] == "blocked" and "without a hand-back" not in str(it.get("reason") or ""):
        return False  # blocked for another cause (BLOCKED hand-back, dependency, Operator): not a lost result
    was = it.get("reason") or it["state"]
    it.pop("recover", None)
    it["state"] = "delivered"
    it["handed_back"] = {"agent": agent, "at": now}
    it["reason"] = f"late hand-back of executor {agent} recovered; was: {was}"
    return True


BLOCK_CLASSES = ("transient", "technical", "substantive", "decision")
REDIAGNOSE_LIMIT = 2  # re-diagnoses of one block while no probe confirms a change of its cause (one cycle)
BLOCK_COOLDOWN = 1800.0  # an unverifiable block is re-diagnosed after this long, within the limit of its cycle
COOLED = ("transient", "technical", "decision")  # classes no probe can clear; ``decision``: no Operator wait recorded
_BLOCK_CAUSE = re.compile(r"^\s*\[?(transient|technical|substantive|decision)\]?\s*[:\-]\s*(.*)$", re.I | re.S)


def block_cause(text: str) -> dict:
    """The structured cause of a ``BLOCKED:`` hand-back (the text after the colon): ``<class>: <cause>`` with a class
    of ``BLOCK_CLASSES``. An untyped or unknown class is ``substantive``. An executor's words never make an Operator
    wait (that comes only from a registered ``operator`` wait): a ``decision`` is an unconfirmed block, re-diagnosed
    within its bound like a technical one."""
    text = " ".join(str(text or "").split())
    m = _BLOCK_CAUSE.match(text)
    if m is None:
        return {"class": "substantive", "cause": text[:300]}
    return {"class": m.group(1).lower(), "cause": m.group(2)[:300]}


def _verifiable(rec: dict, it: dict) -> list[dict]:
    """The item's waits a probe can answer (``wait_verifiable``); a technical wait naming nothing a probe reads (a
    background job of an ended session, CI or a merge without a PR, commit or run) never answers."""
    return [w for w in rec["waits"] if w.get("item") == it["id"] and wait_verifiable(w)]


def block_fingerprint(rec: dict, it: dict, wait_state: Callable[[str], str], result: str = "") -> list[str]:
    """What the probes confirm has cleared for a block: every satisfied wait of the item, every dependency done
    (own graph and another goal's task) and its recorded result merged (``result``: ``result_state``). A block's
    cause is confirmed to have changed only when this set grows; executor ids, the hand-back text and elapsed time
    are not in it, and a probe that cannot answer (``live`` when unknown) never counts as a change."""
    states = {i["id"]: i["state"] for i in rec["items"]}
    own = [w["key"] for w in rec["waits"] if w.get("item") == it["id"]]
    found = [f"wait:{k}" for k in own if wait_state(k) == "satisfied"]
    found += [f"after:{d}" for d in it.get("after", []) if states.get(d) == "done"]
    found += [f"ext:{r}" for r in it.get("ext_after", []) if r not in it.get("ext_open", []) + goal.unmet(it)]
    found += ["result:merged"] if result == "satisfied" else []
    return sorted(found)


LEGACY_REASONS = ("", "dead-wait")  # blocks recorded before structured causes (``legacy_block``)


def handed_back_blocked(it: dict) -> bool:
    """The item's current reason is an executor's ``BLOCKED`` hand-back (not a re-diagnosis that names one)."""
    reason = str(it.get("reason") or "")
    return reason.startswith("executor ") and "handed back BLOCKED" in reason


def legacy_block(rec: dict, it: dict, wait_state: Callable[[str], str]) -> bool:
    """A block recorded before structured causes that nothing else re-examines: a ``BLOCKED`` hand-back, a block on a
    wait the engine found dead, or one without a reason that has waits, when none of its verifiable waits is live. A
    block of the retry bound (``ineffective-retry``, a lost hand-back, a dead producer) is not one: it leaves only on
    a changed input or a merged result."""
    reason = str(it.get("reason") or "")
    if handed_back_blocked(it):
        return True
    if reason not in LEGACY_REASONS or (reason == "" and not any(w.get("item") == it["id"] for w in rec["waits"])):
        return False
    return all(wait_state(w["key"]) != "live" for w in _verifiable(rec, it))


def block_holds(rec: dict, it: dict, wait_state: Callable[[str], str]) -> str:
    """What still holds a blocked item whatever its cause: a recovery hold (``recovery_hold``), a dependency not done
    (own graph, an unresolved name or another goal's task: never bypassed) or a live verifiable wait of its own (the
    probe answers it). ``""``: only its own cause holds it."""
    if hold := recovery_hold(rec, it):
        return hold
    states = {i["id"]: i["state"] for i in rec["items"]}
    if any(states.get(d) != "done" for d in it.get("after", [])) or goal.unmet(it) or it.get("ext_open"):
        return "dependency"
    live = [w["key"] for w in _verifiable(rec, it) if wait_state(w["key"]) == "live"]
    return f"wait {live[0]}" if live else ""


def executor_block(it: dict) -> dict:
    """The structured block of the item's current ``BLOCKED`` hand-back, else ``{}``: a ``block`` left from an earlier
    hand-back is history (its counts stay) and never the cause of a block of the retry bound or the orchestrator."""
    return dict(it.get("block") or {}) if handed_back_blocked(it) else {}


def block_cooling(it: dict, now: float) -> float | None:
    """Seconds until the cooldown re-diagnosis of the current hand-back block whose class no probe can clear (fresh
    or recorded), ``0`` when due, or ``None``: none, a substantive one, or one whose cycle spent the limit."""
    blk = executor_block(it)
    if "fp" not in blk or (blk.get("class") or "substantive") not in COOLED:
        return None
    if blk.get("rediagnosed", 0) - blk.get("cycle", 0) >= REDIAGNOSE_LIMIT:
        return None
    return max(0.0, float(blk.get("at") or 0) + BLOCK_COOLDOWN - now)


def revalidate_block(
    rec: dict, it: dict, wait_state: Callable[[str], str], now: float, result: str = ""
) -> dict | None:
    """The action for a ``blocked`` item whose block may no longer hold, else ``None`` (it stays blocked).

    A fresh hand-back (``fp`` empty) first records what has cleared so far (``block_fingerprint``). The block then
    stays while ``block_holds`` names anything (a held step, a producer, a live Operator wait, a dependency, a live
    verifiable wait). Otherwise it is re-diagnosed when a probe confirms a change (something cleared since it was
    recorded: a wait answered, a dependency done, its PR merged), which starts a new cycle even after the limit, when
    it is a legacy block with nothing recorded, or when its class no probe can clear (``COOLED``) and its cooldown
    is over while its cycle has re-diagnoses left (``REDIAGNOSE_LIMIT``). A re-diagnosis puts it back to ``ready``
    with its existing result (PR, branch) named and ``attempts`` and ``rediagnosed`` (its history) kept; it is never
    ``done`` by itself (only a ``DONE`` hand-back and the orchestrator's acceptance close it). A ``decision`` the
    executor states is never an Operator wait: only a registered ``operator`` wait holds the item for the Operator."""
    blk = executor_block(it)
    if not blk and not legacy_block(rec, it, wait_state):
        return None  # a retry bound or the orchestrator's own block: left to its input or result
    cls = blk.get("class") or "substantive"
    fp = block_fingerprint(rec, it, wait_state, result)
    base = {"item": it["id"], "attempts": it.get("attempts", 0), "release": False}
    if blk and not isinstance(blk.get("fp"), list):  # the executor's own diagnosis is current: record what cleared
        return {**base, "state": "blocked", "why": "block-recorded", "block": {**blk, "class": cls, "fp": fp}}
    if block_holds(rec, it, wait_state):
        return None
    legacy = not blk
    if legacy:  # a legacy block: the fingerprint and counts of an earlier re-diagnosis stay (history, bound)
        blk = {k: v for k, v in (it.get("block") or {}).items() if k in ("fp", "rediagnosed", "cycle")}
    if set(fp) - set(blk.get("fp") or []):
        blk["cycle"] = blk.get("rediagnosed", 0)  # a confirmed change: a new bounded cycle, the history stays
    elif legacy and blk.get("rediagnosed", 0) - blk.get("cycle", 0) >= REDIAGNOSE_LIMIT:
        return None  # its cycle is spent: it stays blocked and is escalated with its diagnosis
    elif not legacy and block_cooling(it, now) != 0:
        return None
    was = str(it.get("reason") or "blocked without a recorded reason")
    blk.update({"class": cls, "fp": fp, "rediagnosed": blk.get("rediagnosed", 0) + 1, "at": now, "was": was[:300]})
    return {**base, "state": "ready", "why": "re-diagnose", "block": blk}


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
        why = str(act.get("why") or "")
        if why in ("dead-producer", "dead-wait", "rejected-wait", "input-changed") or why.startswith("result-kept"):
            item["reason"] = why  # kept on the item (a requeue)
        elif why == "ineffective-retry":
            item["reason"] = f"{why}: {item.get('reason') or 'failed twice on an unchanged input'}"
        agent = str((item.get("producer") or {}).get("agent") or "")
        if act.get("why") == "dead-producer" and act["state"] == "ready" and agent not in ("", "pending"):
            item["recover"] = {"agent": agent, "worktree": "", "why": "its deadline passed"}  # continued, not redone
        if "block" in act:  # a block recorded or re-diagnosed: its cause, fingerprint and re-diagnosis count
            item["block"] = act["block"]
        if why == "re-diagnose":
            item["reason"] = f"re-diagnose: {act['block']['was']}"
            item["rediagnose"] = {"was": act["block"]["was"], "class": act["block"]["class"], "pr": item.get("pr", "")}
        if "unchanged_retries" in act:
            item["unchanged_retries"] = act["unchanged_retries"]
        if act.get("release") and gdir is not None:
            released += goal.release_held(gdir, f"{rec['id']}/{act['item']}")
    return released


def _blocked_by(rec: dict, eff: dict[str, str], actions: list[dict]) -> tuple[list[dict], list[dict]]:
    """Diagnostics only: every ``blocked-by`` item with the root blocked/failed items that hold it (transitively), and
    those roots with their state and reason. Decides nothing."""
    items = {i["id"]: i for i in rec["items"]}
    acts = {a["item"]: a for a in actions}
    cache: dict[str, list[str]] = {}

    def roots_of(iid: str) -> list[str]:
        if iid not in cache:
            cache[iid] = []  # the graph is acyclic (``check_deps``); the guard only keeps a bad record finite
            found: set[str] = set()
            for dep in items[iid]["after"]:
                if eff[dep] in ("blocked", "failed"):
                    found.add(dep)
                elif eff[dep] == "blocked-by":
                    found |= set(roots_of(dep))
            cache[iid] = sorted(found)
        return cache[iid]

    held = [{"item": i["id"], "roots": roots_of(i["id"])} for i in rec["items"] if eff[i["id"]] == "blocked-by"]
    roots = sorted({r for h in held for r in h["roots"]})
    return held, [
        {
            "item": r,
            "state": eff[r],
            "reason": str(acts[r]["why"] if r in acts else items[r].get("reason") or ""),
            **({"class": items[r]["block"]["class"]} if (items[r].get("block") or {}).get("class") else {}),
        }
        for r in roots
    ]


def reconcile(rec: dict, probes: Probes, stop_hook_active: bool = False) -> Decision:  # noqa: C901, PLR0912
    dig = progress(rec)
    if err := goal.check_deps(rec["items"]):
        return Decision("escalate", err, escalation="contradiction", digest=dig)
    goal.resolve_external(rec, probes.goal_item)  # cross-goal dependencies, derived afresh from the other records
    if rec["stopped"]:
        return Decision("wait", "operator-stop", digest=dig)
    items = {i["id"]: i for i in rec["items"]}
    waits = {w["key"]: w for w in rec["waits"]}
    live: list[str] = []
    operator: list[str] = []
    actions: list[dict] = []
    accept: list[str] = []
    eff: dict[str, str] = {}

    def wait_state(key: str | None) -> str:
        w = waits.get(key or "")
        if w is None:
            return "dead"
        if w.get("state") == "satisfied":
            return "satisfied"
        if not wait_verifiable(w):
            return "dead"  # nothing can ever answer it (K12): never satisfied, whatever a probe says; decided again
        if w.get("release"):  # a scope wait needs the reservation back, never the holder's success
            state = "live" if probes.held(w["arg"]) else "satisfied"
        else:
            state = "live" if w["kind"] == "operator" else probes.wait(w["kind"], w["arg"])
            if state == "live" and (ref := wait_target(w)):  # a merge (by anyone), a CI result, a changed head
                seen = probes.ref_state(w["kind"], ref)
                if seen == "satisfied" and w["kind"] in PROBED:
                    state = "satisfied"
                elif seen == "dead" and w["kind"] in ("pr-merged", "checks"):
                    return "rejected"  # closed unmerged, another head merged, CI red: the result is decided again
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
            held = operator_held(rec, it["id"], it.get("wait") or "")
            if held and st in ("satisfied", "dead", "rejected"):  # still the Operator's: neither accepted nor redone
                operator.append(held)
            elif st in ("satisfied", "dead") and handed_back(it):  # a lost wait: its result is kept
                actions.append({"item": it["id"], "state": "delivered", "attempts": it.get("attempts", 0),
                                "why": f"result-kept: wait {st}", "release": False})  # fmt: skip
                accept.append(it["id"])  # accepted in this same decision, not one stop later
            elif pr := merged_result(rec, {**it, "reason": f"{st}-wait"}, probes, it.get("wait") or ""):
                actions.append({"item": it["id"], "state": "delivered", "attempts": it.get("attempts", 0),
                                "why": f"result-kept: {pr} merged", "release": False})  # fmt: skip
                accept.append(it["id"])  # its own PR merged (by anyone): accepted once, never dispatched again
            elif st == "satisfied":
                actions.append(
                    {"item": it["id"], "state": "ready", "attempts": it.get("attempts", 0), "why": "wait-satisfied"}
                )
            elif st in ("dead", "rejected"):
                actions.append(_requeue(it, "dead-wait" if st == "dead" else "rejected-wait"))
            elif waits[it["wait"]]["kind"] == "operator":
                operator.append(waits[it["wait"]]["key"])
            else:
                live.append(waits[it["wait"]]["key"])
        elif s == "delivered":
            accept.append(it["id"])  # the executor handed back: orchestrator work, never done by itself
        elif s in ("failed", "blocked") and (pr := merged_result(rec, it, probes)):
            actions.append({"item": it["id"], "state": "delivered", "attempts": it.get("attempts", 0),
                            "why": f"result-kept: {pr} merged; was: {it['reason']}", "release": False})  # fmt: skip
            accept.append(it["id"])  # verified and accepted by the orchestrator; attempts and history stay
        elif s in ("failed", "blocked") and not recovery_hold(rec, it) and it.get("input") != it.get("last_digest"):
            act = _requeue(it, "input-changed", release=False)  # retried when its input changed
            act["unchanged_retries"] = 0
            actions.append(act)
        elif s == "blocked" and (act := revalidate_block(rec, it, wait_state, probes.now, result_state(it, probes))):
            actions.append(act)  # a block whose cause may have cleared: re-diagnosed, bounded; else it stays
        elif (
            s == "blocked"
            and (executor_block(it) or str(it.get("reason") or "") in LEGACY_REASONS)
            and (hold := block_holds(rec, it, wait_state)).startswith("wait ")
        ):  # a block the answer of its own live verifiable wait releases: the probe answers it, no escalation
            live.append(hold.removeprefix("wait "))
        elif s == "failed" and it.get("unchanged_retries", 0) < 1:
            n = it.get("attempts", 0)  # unchanged input: ONE more attempt (the failed run was counted when settled)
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
    for it in rec["items"]:  # a blocked item a live Operator wait holds: that decision is the Operator's to take
        if eff[it["id"]] == "blocked" and (key := operator_held(rec, it["id"])) and key not in operator:
            operator.append(key)

    for _ in items:  # dependents of blocked items are blocked-by; independent items continue
        for it in rec["items"]:
            if eff[it["id"]] in ("ready",) and any(eff[d] in ("blocked", "failed", "blocked-by") for d in it["after"]):
                eff[it["id"]] = "blocked-by"
    held, roots = _blocked_by(rec, eff, actions)
    running = [i for i in rec["items"] if eff[i["id"]] == "running"]
    chosen: list[dict] = []
    queued: list[str] = []
    dep_blocked: list[str] = []
    conflicts: list[str] = []
    refused: list[str] = []
    for it in rec["items"]:
        if eff[it["id"]] != "ready":
            continue
        # an unresolved name, or a task of another goal not done yet, is a dependency too
        if any(eff[d] != "done" for d in it["after"]) or goal.unmet(it) or it.get("ext_open"):
            dep_blocked.append(it["id"])
            continue
        if any(goal.scopes_overlap(it["scope"], o["scope"]) for o in [*running, *chosen]):
            conflicts.append(it["id"])
            continue
        if probes.slots is not None and len(chosen) >= probes.slots:
            queued.append(it["id"])
        elif probes.reservable({**it, "goal": rec["id"]}):
            chosen.append(it)
        else:
            refused.append(it["id"])
    starved = bool(refused) and not chosen
    has_wake = bool(rec["lease"].get("wakeup"))
    schedule = {
        "active": [i["id"] for i in running],
        "ready": [c["id"] for c in chosen] + queued + refused,
        "dispatch": [c["id"] for c in chosen],
        "free_slots": probes.slots,
        "queued": queued,
        "accept": accept,
        "dep_blocked": dep_blocked[:20],
        "dep_blocked_total": len(dep_blocked),
        "blocked_by": held[:20],
        "blocked_by_total": len(held),
        "blocked_roots": roots[:20],
        "scope_conflicts": conflicts[:20],
        "resource_refusals": refused[:20],
    }
    base = {"digest": dig, "actions": actions, "accept": accept, "schedule": schedule}
    if chosen or accept:
        ids = [c["id"] for c in chosen]
        key = refusal_key(dig, ids, accept, [])
        refuse = should_refuse(rec, key, probes.now)
        return Decision(
            "continue",
            "ready item" if chosen else "accept delivered item",
            items=ids,
            refuse=refuse,
            stalled=not refuse,
            wake=not refuse and not has_wake and not running,
            key=key,
            **base,
        )
    if queued:  # every slot runs an executor: its completion resumes the session (host-signalled, no wake-up)
        return Decision("wait", "executor slots full", waits=["executors"], **base)
    if starved:
        return Decision("wait", "resources", waits=["resources"], wake=not has_wake and not running, **base)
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
        if probes.refresh_waits():  # an Operator merge may have answered it since the cached probe
            return reconcile(rec, probes, stop_hook_active)
        return Decision("escalate", "Operator decision", waits=operator, escalation="scope-cost", **base)
    covered = {c for i in rec["items"] for c in i.get("criteria", [])}
    derive = [c["id"] for c in rec["acceptance"] if c["state"] == "open" and c["id"] not in covered]
    if derive:
        key = refusal_key(dig, [], [], derive)
        refuse = should_refuse(rec, key, probes.now)
        return Decision(
            "continue",
            "derive items from open criteria",
            derive=derive,
            refuse=refuse,
            stalled=not refuse,
            wake=not refuse and not has_wake,
            key=key,
            **base,
        )
    if unresolved := [i["id"] for i in pending if goal.unmet(i)]:  # a name nothing resolves: fix the plan or spec
        why = "unresolved dependency: " + ", ".join(f"{i}<-{'|'.join(goal.unmet(items[i]))}" for i in unresolved[:5])
        return Decision("escalate", why, escalation="contradiction", **base)
    if waiting := [f"goal:{r}" for i in pending for r in i.get("ext_open", [])]:  # another goal's task: not done yet
        return Decision("wait", "cross-goal dependency", waits=[*dict.fromkeys(waiting)], wake=not has_wake, **base)
    if probes.refresh_waits():  # never escalate "no work" on a stale frontier
        return reconcile(rec, probes, stop_hook_active)
    cooling = [i["id"] for i in pending if eff[i["id"]] == "blocked" and block_cooling(i, probes.now) is not None
               and not block_holds(rec, i, wait_state)]  # fmt: skip
    if cooling:  # a re-diagnosis is due after its cooldown: the goal's wake-up runs it, no escalation before
        return Decision("wait", "block cooldown: " + ", ".join(cooling[:5]), waits=["cooldown"], wake=not has_wake,
                        **base)  # fmt: skip
    blocked = [f"{i['id']}:{eff[i['id']]}{_block_label(i) if eff[i['id']] == 'blocked' else ''}" for i in pending]
    return Decision("escalate", "no ready item, no live wait: " + ", ".join(blocked), escalation="scope-cost", **base)


def _block_label(it: dict) -> str:
    """The diagnosis of a blocked item in an escalation: its class, and why nothing re-examines it any more."""
    blk = executor_block(it)
    old = it.get("block") or {}
    if (
        not blk
        and str(it.get("reason") or "") in LEGACY_REASONS
        and old.get("rediagnosed", 0) - old.get("cycle", 0) >= REDIAGNOSE_LIMIT
    ):
        return f"[{it.get('reason') or 'blocked'}: {REDIAGNOSE_LIMIT} re-diagnoses without a confirmed change]"
    if not blk.get("class"):
        return ""
    cls = blk["class"]
    if cls in COOLED and blk.get("rediagnosed", 0) - blk.get("cycle", 0) >= REDIAGNOSE_LIMIT:
        unconfirmed = "no Operator wait recorded, " if cls == "decision" else ""
        spent = f"{REDIAGNOSE_LIMIT} re-diagnoses without a confirmed change, no probe can clear it"
        return f"[{cls}: {unconfirmed}{spent}]"
    return f"[{cls}]"


def digest(rec: dict) -> list[str]:
    """At most 15 lines for SessionStart."""
    items = rec["items"]
    crit = [c["id"] for c in rec["acceptance"] if c["state"] == "open"]
    done = {i["id"] for i in items if i["state"] == "done"}
    ready = [
        i["id"]
        for i in items
        if i["state"] == "ready" and all(d in done for d in i["after"]) and not goal.unmet(i) and not i.get("ext_open")
    ]
    lines = [
        f"goal {rec['id']}: {rec['order'].splitlines()[0][:100] if rec['order'] else ''}",
        *(
            [f"SPECIFICATION DRIFT ({rec['spec_drift']['why']}): {rec['spec_drift']['path']}"]
            if rec.get("spec_drift")
            else []
        ),
        f"lease: {rec['lease']['owner']} epoch {rec['lease']['epoch']}"
        + (" STOPPED by Operator" if rec["stopped"] else ""),
        f"open criteria ({len(crit)}): {', '.join(crit[:8])}",
        f"running: {', '.join(i['id'] for i in items if i['state'] == 'running') or '-'}",
        *(
            [f"delivered (accept): {', '.join(i['id'] for i in items if i['state'] == 'delivered')}"]
            if any(i["state"] == "delivered" for i in items)
            else []
        ),
        f"live waits: {', '.join(w['key'] for w in rec['waits'] if w.get('state') == 'live') or '-'}",
        f"dead waits: {', '.join(w['key'] for w in rec['waits'] if w.get('state') == 'dead') or '-'}",
        f"next ready: {', '.join(ready[:5]) or '-'}",
        f"items: {len(done)}/{len(items)} done",
        *([schedule_line(rec["schedule"])] if rec.get("schedule") else []),
    ]
    if rec.get("recovery"):  # after the drift line: both stay within the first 7 lines the SessionStart digest keeps
        lines.insert(
            2 if rec.get("spec_drift") else 1,
            f"NEEDS RECOVERY: {rec['recovery']['reason']} - resume it (/igx-run-plan), do not start over",
        )
    return lines[:15]


def schedule_line(sched: dict) -> str:
    """One deterministic diagnostics line of the last reconcile."""

    def n(key: str) -> str:
        return str(len(sched.get(key) or []))

    slots = sched.get("free_slots")
    dep = sched.get("dep_blocked_total", len(sched.get("dep_blocked") or []))  # the list is capped, the count is not
    held = sched.get("blocked_by_total", len(sched.get("blocked_by") or []))
    shown = (sched.get("blocked_roots") or [])[:3]
    roots = "; ".join(f"{r['item']}: {r.get('reason') or r['state']}"[:60] for r in shown)
    return (
        f"schedule: active {n('active')}, ready {n('ready')}, "
        f"dispatch {', '.join(sched.get('dispatch') or []) or '-'}, "
        f"free slots {'-' if slots is None else slots}, accept {n('accept')}, dependency-blocked {dep}, "
        f"blocked-by {held}{f' (roots {roots})' if roots else ''}, "
        f"scope conflicts {n('scope_conflicts')}, resource refusals {n('resource_refusals')}, "
        f"stale reservations {n('stale_reservations')}, outcome {sched.get('outcome', '-')} at {sched.get('at', '-')}"
    )


FETCH_PAUSE = 300.0  # the remote-tracking ref is refreshed at most this often (never on every Stop)
FETCH_TIMEOUT = 20
PROBE_PAUSE = 120.0  # a PR or commit is asked about at most this often; an unanswered question too
PROBE_TIMEOUT = 15
_CI_BAD = {"FAILURE", "ERROR", "CANCELLED", "TIMED_OUT", "ACTION_REQUIRED", "STARTUP_FAILURE", "STALE"}
_CI_GOOD = {"SUCCESS", "NEUTRAL", "SKIPPED"}


def _gh_json(args: list[str], cwd: Path) -> object | None:
    """One bounded ``gh`` call; ``None`` when it cannot answer (offline, no ``gh``, no access, bad output)."""
    try:
        done = subprocess.run(  # noqa: S603
            ["gh", *args], cwd=cwd, capture_output=True, check=False, timeout=PROBE_TIMEOUT,  # noqa: S607
        )  # fmt: skip
        return json.loads(done.stdout) if done.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _ci(runs: list) -> str:
    """CI state of check runs and status contexts: dead on a failure, satisfied when all passed, else live."""
    states = [str(r.get("conclusion") or r.get("state") or "").upper() for r in runs if isinstance(r, dict)]
    pending = any(str(r.get("status") or "").upper() not in ("", "COMPLETED") for r in runs if isinstance(r, dict))
    if any(s in _CI_BAD for s in states):
        return "dead"
    return "satisfied" if states and not pending and all(s in _CI_GOOD for s in states) else "live"


CI_WORKFLOW = "unit-tests.yml"  # the regression gate: its workflow_dispatch profiles are the heavy-run channel
CI_REF = re.compile(r"ci:([a-z0-9_]+)@([0-9a-f]{40})")
# profiles that check out the SHA they name, with the reviewed workflow of development
SHA_BOUND_PROFILES = ("diagnostics_full", "pt_v03", "pt_b01", "pt_b02")


def ci_title(profile: str, sha: str) -> str:
    """The run name a dispatched regression gate run carries (``run-name`` in the workflow): profile and exact SHA."""
    return f"ci {profile} @ {sha}"


def ci_run_of(ref: str, runs: list) -> dict | None:
    """The newest dispatched run of ``ci:<profile>@<sha>`` that ran on that SHA.
    ``diagnostics_full``, ``pt_v03``, ``pt_b01`` and ``pt_b02`` check out the SHA they name (and fail on a mismatch)
    with the reviewed workflow of ``development``; every other profile tests the head it ran on (it must be the SHA)."""
    m = CI_REF.fullmatch(ref)
    if not m:
        return None
    profile, sha = m.groups()
    own = [
        r for r in runs
        if isinstance(r, dict) and r.get("displayTitle") == ci_title(profile, sha)
        and (r.get("headBranch") == "development" if profile in SHA_BOUND_PROFILES else r.get("headSha") == sha)
    ]  # fmt: skip
    return max(own, key=lambda r: int(r.get("databaseId") or 0), default=None)


def ref_verdict(kind: str, ref: str, pr: dict | None, runs: list | None) -> str:
    """Pure: the state of a wait of ``kind`` on ``ref`` from what GitHub answered (``None``: no answer -> live).

    A merged PR satisfies any wait on it, whoever merged it (the orchestrator or the Operator); a merge of another
    head than the one a ``pr-merged`` wait pinned, or a PR closed unmerged, kills that wait (the item is decided
    again, never closed by the merge); ``checks`` follow CI of the pinned head (a pushed new head kills them)."""
    m = re.fullmatch(r"pr:(\d+)(?:@([0-9a-f]{7,40}))?", ref)
    if m and pr is not None:
        head, pin = str(pr.get("headRefOid") or ""), m.group(2) or ""
        moved = bool(pin) and not head.startswith(pin)
        state = str(pr.get("state") or "").upper()
        if kind == "checks":
            return "dead" if moved else _ci(list(pr.get("statusCheckRollup") or []))
        if state == "MERGED":
            return "dead" if moved and kind in ("pr-merged", "operator") else "satisfied"  # a decision on one head
        return "dead" if state == "CLOSED" else "live"
    if ref.startswith("sha:") and kind == "checks" and runs is not None:
        return _ci(runs)
    if ref.startswith("ci:") and runs is not None and (run := ci_run_of(ref, runs)):  # a heavy run (R3)
        return _ci([run])
    return "live"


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

    def held(rid: str) -> bool:
        return any(r["id"] == rid for r in goal._alloc(gdir)["reservations"])  # noqa: SLF001

    cache_file = gdir / ".probe-cache"  # not ``*.json``: never read as a goal record
    fresh: list[bool] = []  # set once the cached answers were dropped for this decision
    asked: set[str] = set()  # refs asked during this decision (a cache hit counts)

    def ask(ref: str) -> tuple[dict | None, list | None]:
        """What GitHub says about ``ref``, at most once per ``PROBE_PAUSE`` across hooks (an answer is cached)."""
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
        hit = cache.get(ref) if isinstance(cache, dict) else None
        asked.add(ref)
        if isinstance(hit, dict) and when - float(hit.get("at") or 0) < PROBE_PAUSE and not fresh:
            return hit.get("pr"), hit.get("runs")
        cwd = gdir.parent.parent if gdir.parent.name == ".git" else Path.cwd()
        pr: object | None = None
        runs: object | None = None
        if ref.startswith("pr:"):
            number = ref[3:].split("@", 1)[0]
            pr = _gh_json(["pr", "view", number, "--json", "state,headRefOid,mergedAt,statusCheckRollup"], cwd)
        elif ref.startswith("sha:"):
            api = f"repos/{{owner}}/{{repo}}/commits/{ref[4:]}/check-runs"
            answer = _gh_json(["api", api], cwd)
            runs = answer.get("check_runs") if isinstance(answer, dict) else None
        elif CI_REF.fullmatch(ref):
            fields = "databaseId,displayTitle,headSha,headBranch,status,conclusion,url"
            runs = _gh_json(
                ["run", "list", "--workflow", CI_WORKFLOW, "--event", "workflow_dispatch", "--json", fields,
                 "--limit", "100"],
                cwd,
            )  # fmt: skip
        pr = pr if isinstance(pr, dict) else None
        runs = runs if isinstance(runs, list) else None
        cache = cache if isinstance(cache, dict) else {}
        cache = {k: v for k, v in cache.items() if isinstance(v, dict) and when - float(v.get("at") or 0) < 86400}
        cache[ref] = {"at": when, "pr": pr, "runs": runs}
        with contextlib.suppress(OSError):
            cache_file.write_text(json.dumps(cache), encoding="utf-8")
        return pr, runs

    def ref_state(kind: str, ref: str) -> str:
        pr, runs = ask(ref)
        return ref_verdict(kind, ref, pr, runs)

    def refresh_waits() -> bool:
        """Once per decision, and only when a wait was probed: its next answer bypasses the cache."""
        if fresh or not asked:
            return False
        fresh.append(True)
        return True

    goal_item = _goal_lookup(gdir)  # each other record is read once per set of probes

    return Probes(
        now=when,
        goal_item=goal_item,
        wait=wait,
        reservable=reservable,
        evidence_valid=evidence,
        refresh_remote=refresh,
        held=held,
        ref_state=ref_state,
        refresh_waits=refresh_waits,
    )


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
    if not goal.same_session(session, owner):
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
            record_refusal(rec, decision, now)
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
    known = {i["id"] for i in rec["items"] if i["id"] not in gone} | {i["id"] for i in new["items"]}
    for i in rec["items"]:  # a step that covered specification tasks hands its dependents over to those tasks
        if i["id"] in gone and i["id"] not in remap and i.get("covers"):
            remap[i["id"]] = [c for c in i["covers"] if c in known]
        i.pop("unmet_after", None)  # derived: recomputed below from the plan lines, never carried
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
            rec["items"].append({**step, "after": []})  # its edges go through ``wanted``: never an id the record lacks
            have[step["id"]] = rec["items"][-1]
            wanted += [(have[step["id"]], dep) for dep in step["after"]]
            continue
        if step.get("explicit_id") and "plan_key" not in item and not _from_plan(item):
            wanted += [(item, dep) for dep in step["after"]]  # an exported CLI item: only its dependencies are merged
            continue
        item["title"] = step["title"]
        if item.get("plan_state") != step["plan_state"] or item.get("plan_wait") != step["plan_wait"]:
            item["state"] = step["state"]
            if step.get("wait"):
                old = {step["wait"], item.get("wait")}  # a changed wait is a new wait: the old one goes
                rec["waits"] = [w for w in rec["waits"] if w["key"] not in old]
                item["wait"] = step["wait"]
            elif step.get("reason") == "dead-wait":  # the new text names nothing a probe reads (K12): no wait
                old_key = item.pop("wait", None)
                rec["waits"] = [w for w in rec["waits"] if w["key"] != old_key]
                item["reason"] = "dead-wait"
        elif step.get("wait") and item.get("state") == "waiting" and item.get("wait") != step["wait"]:
            rec["waits"] = [w for w in rec["waits"] if w["key"] != item.get("wait")]  # a kind an older parser read
            item["wait"] = step["wait"]
        item.update(plan_state=step["plan_state"], plan_wait=step["plan_wait"])
        if step.get("covers"):
            item["covers"] = step["covers"]
        wanted += [(item, dep) for dep in step["after"]]
    removed += _merge_spec(rec, new)
    have = {i["id"]: i for i in rec["items"]}
    for src in new["items"]:  # what the plan itself adds to an item (a spec item too); a name nothing resolves is unmet
        if (item := have.get(src["id"])) is not None:
            wanted += [(item, dep) for dep in src.get("plan_after", [])]
            if src.get("unmet_after"):
                item["unmet_after"] = list(src["unmet_after"])
    for item, dep in wanted:  # a dependency the plan file names is added, never replaced; a cycle stays unmet
        if dep not in have:  # the plan names an item the record lacks (a drifted specification): unmet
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


def _merge_spec(rec: dict, new: dict) -> list[str]:
    """Make the pinned specifications exactly the ones the plan names now; returns what was kept, for the log.

    A named specification the record is not pinned to is adopted with its scope (a clash of task ids with another
    specification leaves it unpinned: the drift names it). A pinned one the plan no longer names is unpinned: its items
    and criteria go, unless the item is done or has a met criterion (kept, reported). An already pinned one is never
    touched here: its accepted revision stands until ``igx_goal spec-sync``.
    """
    named = goal.plan_named(new, Path())  # ``source_plan`` of an import is absolute
    kept: list[str] = []
    for pin in [p for p in goal.spec_pins(rec) if p["path"] not in named]:
        path = pin["path"]
        met = {c["id"] for c in rec["acceptance"] if c["state"] == "met"}
        mine = [i for i in rec["items"] if i.get("spec") == path]
        keep = {i["id"] for i in mine if i["state"] == "done" or met & set(i.get("criteria", []))}
        drop = {i["id"] for i in mine} - keep
        kept += [f"{i} kept: specification {path} is no longer named by the plan" for i in sorted(keep)]
        dropped = {c for i in mine if i["id"] in drop for c in i.get("criteria", [])}
        rec["items"] = [i for i in rec["items"] if i["id"] not in drop]
        for i in rec["items"]:
            i["after"] = [d for d in i["after"] if d not in drop]
        rec["acceptance"] = [c for c in rec["acceptance"] if c["id"] not in dropped]
        rec["spec_refs"] = [p for p in rec["spec_refs"] if p is not pin]
    have = {p["path"] for p in goal.spec_pins(rec)}
    for pin in [p for p in goal.spec_pins(new) if p["path"] not in have]:
        known_i, known_c = {i["id"] for i in rec["items"]}, {c["id"] for c in rec["acceptance"]}
        rec["spec_refs"].append(pin)
        rec["items"] += [dict(i) for i in new["items"] if i.get("spec") == pin["path"] and i["id"] not in known_i]
        rec["acceptance"] += [
            dict(c) for c in new["acceptance"] if c["source"] == f"spec:{pin['path']}" and c["id"] not in known_c
        ]
    return kept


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
    if not goal.same_session(lease["owner"], session):  # the pointer names this session as owner: a new epoch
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
            {
                "time": now,
                "goal": rec["id"],
                "reason": "dependency on a removed plan step dropped",
                "after": removed,
            },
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


# --- executors observed on the host -----------------------------------------------------------------------------
# The host keeps one record per sub-agent: ``<projects>/<key>/<cli session>/subagents/agent-<id>.meta.json`` (type,
# description, ``finished``; ``stoppedByUser`` or ``worktreeCleanlyRemoved`` on some ended records) beside its
# transcript ``agent-<id>.jsonl`` (first line: the prompt). A record without an end marker is live only while its
# transcript moves (``AGENT_IDLE``): a killed executor or a restarted host never holds an item or a slot. That is the
# only truth about which executors run; the goal record follows it, whatever the orchestrator registered or forgot.

EXECUTOR_TYPES = ("igx-implementer",)  # the executors the slot limit counts
READER_TYPES = ("Explore", "Plan", "igx-reviewer", "claude-code-guide", "statusline-setup", "web-fetch")  # own no item
DEFAULT_SLOTS = 6
LAUNCH_GRACE = 180.0  # a registered executor without a host record after this long never started
STOP_GRACE = 30.0  # at Stop the turn's launches are done: the host has written their records by now
AGENT_TTL = 3600.0
AGENT_IDLE = 3600.0  # an unfinished executor record whose transcript did not move for this long is dead
TASK_BEAT = 300.0  # a bounded command (``igx_bounded``) whose record moved within this long still works
_ENDED = ("stoppedByUser", "worktreeCleanlyRemoved")  # end markers of host records without ``finished``
_REF = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)+")
_ITEM_LINE = re.compile(r"^\s*Items?:\s*(.+)$", re.MULTILINE)
_HAND_BACK = re.compile(r"^\s*(DONE|BLOCKED|WAITING):", re.MULTILINE)  # the final verdict line
# a host background command of the executor: started (tool result) and ended (its task notification)
_BG_STARTED = re.compile(r"(?:running in background with ID: |moved to the background \(ID: )([A-Za-z0-9]+)")
_BG_ENDED = re.compile(r"<task-notification>(?:\\n|\s)*<task-id>([A-Za-z0-9]+)</task-id>")


@dataclass
class HostAgent:
    id: str
    type: str
    finished: bool
    refs: frozenset[str]  # the ids it was assigned: ``Item:`` lines of the prompt, the description's leading id
    path: Path | None = None  # the transcript (read only for a lost notification)
    silent: float = 0.0  # seconds since the record or its transcript last moved
    stale: bool = False  # unfinished, silent for longer than ``AGENT_IDLE`` and no command of its own works: dead
    worktree: str = ""  # where it works: what it left is recovered from there
    busy: bool = False  # a command it started still works: a bounded one in its worktree or a host background one


@dataclass
class HostView:
    observable: bool = False  # the session's transcript exists: a missing executor record is meaningful
    agents: dict[str, HostAgent] = field(default_factory=dict)
    session: str = ""  # whose view it is: only the session that owns an executor may settle it as lost

    def active(self) -> list[HostAgent]:
        return [a for a in self.agents.values() if not a.finished and not a.stale]


def _refs(text: str) -> set[str]:
    return {t for t in _REF.findall(text) if any(c.isdigit() for c in t) and len(t) >= 4}


def _prompt(path: Path) -> str:
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            first = json.loads(handle.readline() or "{}")
    except (OSError, ValueError):
        return ""
    content = (first.get("message") or {}).get("content") if isinstance(first, dict) else ""
    if isinstance(content, list):
        content = " ".join(str(c.get("text") or "") for c in content if isinstance(c, dict))
    return str(content or "")


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _command_works(tree: str, now: float) -> bool:
    """A bounded command recorded as running in ``tree`` whose wrapper wrote its record within ``TASK_BEAT``.

    The wrapper beats while its command works and ends a command without progress itself: a silent transcript above
    a beating record is an executor waiting for a valid long run, never a deadlock."""
    if not tree:
        return False
    try:
        for record in (Path(tree) / ".tmp" / "session" / "tasks").glob("*.task.json"):
            if now - _mtime(record) <= TASK_BEAT and json.loads(record.read_text(encoding="utf-8")).get("state") == (
                "running"
            ):
                return True
    except (OSError, ValueError, AttributeError):
        return False
    return False


def _background_pending(path: Path | None) -> bool:
    """A host background command the executor started whose task notification has not arrived yet: the host
    resumes the executor with that notification, so its turn ended on a wait, not on a lost result."""
    text = b"\n".join(_tail(path)).decode("utf-8", errors="replace")
    return bool(set(_BG_STARTED.findall(text)) - set(_BG_ENDED.findall(text)))


def host_view(session: str, now: float | None = None) -> HostView:
    """Sub-agents of ``session`` as the host records them; an empty, unobservable view on any failure."""
    now = time.time() if now is None else now
    try:
        cli = goal.cli_session(session)
        roots = goal.projects_dirs()
        view = HostView(observable=any(any(r.glob(f"*/{cli}.jsonl")) for r in roots), session=session)
        for meta in (m for r in roots for m in r.glob(f"*/{cli}/subagents/agent-*.meta.json")):
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            aid = meta.name[len("agent-") : -len(".meta.json")]
            transcript = meta.with_name(f"agent-{aid}.jsonl")
            head = str(data.get("description") or "").split(maxsplit=1)
            refs = {head[0].rstrip(":,;")} if head else set()
            for line in _ITEM_LINE.findall(_prompt(transcript)):
                refs |= {r.strip() for r in re.split(r"[,\s]+", line) if r.strip()}
            ended = data.get("finished") is True or any(data.get(k) for k in _ENDED)
            silent = max(0.0, now - max(_mtime(meta), _mtime(transcript)))
            tree = str(data.get("worktreePath") or "")
            busy = not any(data.get(k) for k in _ENDED) and (
                _command_works(tree, now) or (silent <= AGENT_IDLE and _background_pending(transcript))
            )
            view.agents[aid] = HostAgent(
                aid,
                str(data.get("agentType") or ""),
                ended,
                frozenset(r for r in refs if r),
                transcript,
                silent,
                not ended and silent > AGENT_IDLE and not busy,
                tree,
                busy,
            )
        return view
    except Exception:  # noqa: BLE001 - an unreadable host never changes a decision
        return HostView()


HAND_BACK_TOOL = "SubagentHandback"  # the host tool an executor reports to its caller with


def _message_parts(line: bytes) -> tuple[str | None, str]:
    """``(hand-back message or None, text)`` of an assistant line of a transcript; ``(None, "")`` otherwise."""
    try:
        data = json.loads(line)
    except ValueError:
        return None, ""
    msg = data.get("message") if isinstance(data, dict) else None
    if data.get("type") != "assistant" or not isinstance(msg, dict):
        return None, ""
    content = msg.get("content")
    if not isinstance(content, list):
        return None, str(content or "")
    parts = [c for c in content if isinstance(c, dict)]
    back = next(
        (
            str((c.get("input") or {}).get("message") or "")
            for c in parts
            if c.get("type") == "tool_use" and c.get("name") == HAND_BACK_TOOL
        ),
        None,
    )
    return back, "\n".join(str(c.get("text") or "") for c in parts if c.get("type") == "text")


def _incoming(line: bytes) -> bool:
    """A user message that is not a tool result: the prompt, or a message that resumed the executor."""
    try:
        data = json.loads(line)
    except ValueError:
        return False
    msg = data.get("message") if isinstance(data, dict) else None
    if data.get("type") != "user" or not isinstance(msg, dict):
        return False
    content = msg.get("content")
    if isinstance(content, list):
        return any(isinstance(c, dict) and c.get("type") != "tool_result" for c in content)
    return bool(content)


def _tail(path: Path | None) -> list[bytes]:
    """The last lines of a transcript (at most 256 KiB); ``[]`` when it cannot be read."""
    if path is None:
        return []
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 262144))
            lines = handle.read().splitlines()
    except OSError:
        return []
    return lines[1:] if size > 262144 else lines  # a cut line


def _tail_verdict(path: Path | None) -> str:
    """``DONE`` / ``BLOCKED`` / ``WAITING`` of a finished executor's final message (its verdict line), else ``""``.

    The latest hand-back tool call counts, else the last assistant text: a verdict word in the prompt or in tool
    output is no hand-back.
    """
    found = _HAND_BACK.findall(_tail_hand_back(path))
    return found[-1] if found else ""


def _tail_hand_back(path: Path | None) -> str:
    """The text that carries a finished executor's verdict (its latest hand-back, else its last assistant text)."""
    last_text = None
    for line in reversed(_tail(path)):  # the latest hand-back wins, whatever text follows it
        if _incoming(line):
            break  # the message that started or resumed this round: older verdicts belong to an earlier round
        back, text = _message_parts(line)
        if back is not None:
            return back
        if last_text is None and text:
            last_text = text
    return last_text or ""  # no hand-back tool call: the final text message


def _blocked_text(text: str) -> str:
    """What follows the last ``BLOCKED:`` verdict of ``text`` (to the end), else ``""``."""
    found = list(re.finditer(r"^\s*BLOCKED:(.*)", text or "", re.MULTILINE | re.DOTALL))
    return found[-1].group(1) if found else ""


def executor_limit(root: Path | None) -> int:
    """``max_parallel`` of ``igx-implementer`` in the role registry (stdlib parse), else ``DEFAULT_SLOTS``."""
    try:
        text = (root / "governance/agent-control-plane/role_registry.yaml").read_text(encoding="utf-8")  # type: ignore[operator]
        block = re.search(r"^\s+igx-implementer:\s*\n((?:\s{4,}.*\n)+)", text, re.MULTILINE)
        found = re.search(r"max_parallel:\s*(\d+)", block.group(1)) if block else None
        return int(found.group(1)) if found else DEFAULT_SLOTS
    except (OSError, TypeError, AttributeError):
        return DEFAULT_SLOTS


def _item_refs(item: dict) -> set[str]:
    """Task-id tokens of a title (``ECS-S1-03``, ``AFS-A-04``): an upper-case prefix, so ``utf-8`` never binds."""
    return {t for t in _refs(str(item.get("title") or "")) if t.split("-")[0].split("_")[0].isupper()}


def _match(items: list[dict], agent: HostAgent) -> list[dict]:
    """Items ``agent`` was assigned: named on an ``Item:`` line or as its description's leading id (exact), else
    by a task id of the item's title. A mere mention elsewhere in the prompt never binds."""
    exact = [i for i in items if i["id"] in agent.refs]
    return exact or [i for i in items if _item_refs(i) & agent.refs]


def _assigned(rec: dict, agent: HostAgent) -> bool:
    """``agent`` is placed: it holds a running item of ``rec``."""
    return any((i.get("producer") or {}).get("agent") == agent.id for i in rec["items"])


def _goal_lookup(gdir: Path | None) -> Callable[[str, str], dict | None]:
    """One item of another goal's record, read-only; each record is read once per lookup object. Unknown or
    unreadable goal or task, or no goals dir: None (fail closed)."""
    cache: dict[str, dict | None] = {}

    def lookup(g: str, task: str) -> dict | None:
        if g not in cache:
            try:
                cache[g] = goal.load(gdir, g) if gdir is not None else None
            except (goal.GoalError, goal.NotFound):
                cache[g] = None
        found = cache[g]
        return next((i for i in (found or {}).get("items", []) if isinstance(i, dict) and i.get("id") == task), None)

    return lookup


def _startable(rec: dict, agent: HostAgent | None = None, now: float = 0.0, gdir: Path | None = None) -> list[dict]:
    """Ready items of ``rec`` an executor may take: dependencies accepted (cross-goal ones read live from the other
    records, never from the saved field), and not just settled for ``agent`` (a late notification) unless it has
    worked since (resumed by a message)."""
    goal.resolve_external(rec, _goal_lookup(gdir))
    done = {i["id"] for i in rec["items"] if i["state"] == "done"}

    def fresh(i: dict) -> bool:
        mark = i.get("settled_by") or {}
        if agent is None or not isinstance(mark, dict) or mark.get("agent") != agent.id:
            return True
        return now - agent.silent > float(mark.get("at") or 0)  # its transcript moved after the settlement

    return [
        i
        for i in rec["items"]
        if i["state"] == "ready"
        and set(i.get("after", [])) <= done
        and not goal.unmet(i)
        and not i.get("ext_open")
        and fresh(i)
    ]


def _placed_elsewhere(siblings: list[dict], agent: HostAgent) -> bool:
    """``agent`` holds or was assigned an item of another goal of the session: never an unknown executor here."""
    return any(_assigned(r, agent) or (agent.type in EXECUTOR_TYPES and _match(r["items"], agent)) for r in siblings)


def observe(
    rec: dict,
    view: HostView,
    now: float,
    gdir: Path | None = None,
    grace: float = LAUNCH_GRACE,
    siblings: list[dict] | None = None,
) -> list[dict]:
    """Bring the running items of ``rec`` in line with the host's executors; returns the changes (for the log).

    A running item whose executor finished (its notification was lost) is settled; one whose executor never
    appeared is requeued (failed launch); an executor nobody registered is bound to the ready items it names."""
    owner = rec["lease"]["owner"]
    changes: list[dict] = []
    bound: set[str] = set()
    if view.session and not goal.same_session(view.session, owner):
        return changes  # another session's view of the host proves nothing about this goal's executors

    def settle(it: dict, state: str, why: str, left: HostAgent | None = None) -> None:
        it["settled_by"] = {"agent": str((it.pop("producer", None) or {}).get("agent") or ""), "at": now}
        it["state"] = state
        it.pop("recover", None)
        if state == "delivered":
            it["handed_back"] = dict(it["settled_by"])
        if state == "ready":
            it["reason"] = why  # kept on the item: the log alone never explains a requeue or a block
            it["attempts"] = it.get("attempts", 0) + 1
            it["state"] = "blocked" if it["attempts"] >= MAX_ATTEMPTS else "ready"
            if left is not None:  # it produced no result: what it left is continued, never redone
                it["recover"] = {"agent": left.id, "worktree": left.worktree, "why": why}
        if gdir is not None:
            goal.release_held(gdir, f"{rec['id']}/{it['id']}")
        changes.append({"item": it["id"], "state": it["state"], "why": why})

    for it in rec["items"]:
        prod = it.get("producer") or {}
        if it["state"] != "running" or "agent" not in prod:
            continue
        if view.session and prod.get("session") and not goal.same_session(view.session, str(prod["session"])):
            continue  # launched by another session: only that session's view can tell it is lost
        agent = view.agents.get(str(prod["agent"]))
        if agent is None and prod["agent"] == "pending":
            since = float(prod.get("since") or 0)
            free = [  # a live executor first; else one that already finished after the registration
                a
                for a in sorted(view.agents.values(), key=lambda a: a.finished)
                if a.type in EXECUTOR_TYPES
                and (a.id not in bound or it["id"] in a.refs)  # one executor takes every item it names exactly
                and not a.stale
                and (not a.finished or now - a.silent >= since)
                and it in _match([it], a)
            ]
            agent = free[0] if free else None
            if agent is not None:
                prod["agent"] = agent.id
        if agent is not None:
            bound.add(agent.id)
            verdict = _tail_verdict(agent.path) if agent.finished else ""
            waits = verdict == "WAITING" or (not verdict and agent.busy)  # resumed by the event it waits for
            if agent.finished and not waits:  # SubagentStop never settled it
                state = {"DONE": "delivered", "BLOCKED": "blocked"}.get(verdict, "ready")  # no hand-back: retried
                settle(it, state, "executor finished, notification lost", agent)
            elif agent.finished and not agent.busy and agent.silent > AGENT_IDLE:  # it waited, never resumed
                settle(it, "ready", f"executor waited without a resume for {int(agent.silent)} s", agent)
            elif agent.stale:
                settle(it, "ready", f"executor silent for {int(agent.silent)} s", agent)
            else:  # it works, or its turn ended above a command of its own that still works
                prod["deadline"] = max(float(prod.get("deadline") or 0), now + AGENT_TTL)
        elif view.observable and prod.get("since") and now - float(prod["since"]) > grace:
            unknown = [  # a reader, or an executor holding an item of a sibling goal, is placed
                a
                for a in view.active()
                if a.id not in bound
                and a.type not in READER_TYPES
                and not _assigned(rec, a)
                and not _placed_elsewhere(siblings or [], a)
            ]
            if unknown:  # a live agent nobody can place may be its executor: never requeue under it
                prod["deadline"] = max(float(prod.get("deadline") or 0), now + AGENT_TTL)
            else:
                settle(it, "ready", "executor never started or vanished")
    for it in rec["items"]:
        mark = it.get("settled_by") or {}
        agent = view.agents.get(str(mark.get("agent") or ""))
        if agent is not None and agent.finished and now - agent.silent > float(mark.get("at") or now):
            if recover_hand_back(rec, it, agent.id, _tail_verdict(agent.path), now):
                changes.append({"item": it["id"], "state": "delivered", "why": f"late hand-back of {agent.id}"})
    for agent in view.active():
        if agent.type not in EXECUTOR_TYPES:  # a reader (Explore, Plan) never owns an item
            continue
        startable = _startable(rec, agent, now, gdir)
        named = [i for i in startable if i["id"] in agent.refs]  # a bound executor takes only what it names exactly
        for it in named if agent.id in bound else _match(startable, agent):
            it["state"] = "running"
            it["producer"] = {"agent": agent.id, "session": owner, "deadline": now + AGENT_TTL, "since": now}
            changes.append({"item": it["id"], "state": "running", "why": f"executor {agent.id} observed"})
            bound.add(agent.id)
    return changes


def free_slots(records: list[dict], view: HostView, limit: int) -> int:
    """Executor slots left: the limit minus live executors and registered ones the host does not show yet.

    An item registered as ``pending`` whose executor the host already shows (not yet bound) is that executor:
    counted once, whether or not ``observe`` ran first."""
    live = [a for a in view.active() if a.type in EXECUTOR_TYPES]
    running = [
        i for r in records for i in r["items"] if i["state"] == "running" and "agent" in (i.get("producer") or {})
    ]
    named = {str(i["producer"]["agent"]) for i in running}
    spare = [a for a in live if a.id not in named]
    extra = 0
    for it in running:
        aid = str(it["producer"]["agent"])
        if aid in view.agents:
            continue
        hit = next((a for a in spare if it in _match([it], a)), None) if aid == "pending" else None
        if hit is not None:
            spare.remove(hit)
            continue
        extra += 1
    return max(0, limit - len(live) - extra)


def _block_reason(rec: dict, decision: Decision) -> str:
    titles = {i["id"]: i.get("title", i["id"]) for i in rec["items"]}
    sched = decision.schedule
    if decision.items:
        slots = sched.get("free_slots")
        names = "; ".join(f"{k}: {titles.get(k, k)[:80]}" for k in decision.items)
        text = (
            f"Dispatch now ({len(decision.items)} ready, "
            f"{'unbounded' if slots is None else slots} free executor slot(s)), one background executor each: "
            f"{names}. Start each executor's description with its item id and put an `Item: <id>` line in its prompt "
            "so the hooks track it."
        )
    elif decision.derive:
        text = f"Derive plan steps for the open criteria: {', '.join(decision.derive[:5])}."
    else:
        text = ""
    for it in rec["items"]:
        left = it.get("recover") if it["id"] in decision.items else None
        if left:
            text += (
                f" {it['id']}: its executor {left['agent']} ended without a result ({left['why']}); stop it if it "
                f"still runs and continue from its work{' in ' + left['worktree'] if left.get('worktree') else ''}, "
                "do not start the step over."
            )
    for it in rec["items"]:
        again = it.get("rediagnose") if it["id"] in decision.items else None
        if again:
            text += (
                f" {it['id']}: re-diagnose its {again['class']} block ({again['was']}) against the current state; "
                f"continue from its existing result{' (PR ' + str(again['pr']) + ')' if again.get('pr') else ''}, do "
                "not start over; hand back DONE when the step now meets its criteria, else `BLOCKED: <class>: <cause>`."
            )
    if decision.accept:
        text += f" Delivered, verify and accept (then `item --state done`): {', '.join(decision.accept[:8])}."
    if rec.get("source_plan"):
        text += " A plan step that waits is `- [!] <step> - waiting: <who>`; a finished step is `- [x]`."
    text += (
        " A step that waits on a test, CI, review, merge or the Operator never holds back independent ready steps. "
        "Stop only with ESCALATION: <type>, or when nothing unblocked is left."
    )
    spec = [i for i in rec["items"] if i["id"] in decision.items and i.get("spec_task")]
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


UNSIGNALLED = ("operator", "pr-merged", "checks", "resources", "item")  # waits the host never signals by itself
_WAKE_REASON = (
    "This turn ends on work nothing is certain to signal (an Operator, PR merge or CI result, a released resource, "
    "a sub-agent whose completion notice can be lost or that stops making progress, or ready work without a free "
    "resource or a started executor) and goal {goal} has no wake-up. Register ONE scheduled wake-up for this goal "
    "with the session's native scheduler ({interval} minutes, "
    "fires when idle, prompt: run `igx_goal status {goal}` and reconcile), record it with `igx_goal wake {goal} "
    "--job <job id> --session <session> --epoch <epoch>`, then end the turn with `WAITING: <what>`. Without a "
    "scheduler tool record `--job none` and end with `WAITING:`."
)


def waiting_on(rec: dict) -> list[dict]:
    """Every open wait of the goal: its item, its cause, the producer of the event that ends it, and whether that
    event is certain to reach the session (``signalled``). Only a process the hooks probe is: a sub-agent's completion
    notice can be lost and a deadlocked one sends none, so both need the goal's wake-up like any external wait."""
    waits = {w["key"]: w for w in rec["waits"]}
    found: list[dict] = []
    for it in rec["items"]:
        w = waits.get(it.get("wait") or "")
        prod = it.get("producer") or {}
        if it["state"] == "waiting" and w and w.get("state") != "satisfied":
            by = f"pid {w['producer']['pid']}" if w.get("producer") else w["kind"]
            found.append({"item": it["id"], "on": w["key"], "producer": by,
                          "signalled": bool(w.get("producer")) or w["kind"] not in UNSIGNALLED})  # fmt: skip
        elif it["state"] == "running" and prod:
            by = f"pid {prod['pid']}" if prod.get("pid") else f"sub-agent {prod.get('agent')}"
            found.append({"item": it["id"], "on": "executor", "producer": by, "signalled": bool(prod.get("pid"))})
    return found


def _needs_wakeup(rec: dict, decision: Decision, stop_hook_active: bool) -> bool:
    """Refuse once per digest when the turn ends with nothing certain to signal it and the goal has no wake-up: an
    unsignalled wait, a running sub-agent (a lost notice, a deadlock), ready work that waits for resources, or ready
    work left after the refusal bound."""
    if rec["stopped"] or rec["lease"].get("wakeup") or (rec.get("refusal") or {}).get("digest") == decision.digest:
        return False
    if decision.wake and (decision.outcome == "continue" or decision.waits in (["resources"], ["cooldown"])):
        return True  # host-signalled work is absent: only a scheduled wake-up resumes this goal
    open_ = [w for w in waiting_on(rec) if not w["signalled"]]
    if any(w["on"] == "executor" for w in open_):
        return True  # whatever else the turn ends on: nothing else notices an executor that stops working
    if stop_hook_active or decision.outcome not in ("wait", "escalate"):
        return False
    return bool(open_)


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
    plan = rec.get("source_plan")
    if why == "revision" and drift.get("current") != "missing":
        body = f"{path} changed since it was pinned. Review it, then run `{sync}`."
    elif why == "defect":  # a specification task without a readable acceptance criterion: never replaced by its title
        body = (
            f"{path} gives no readable `Acceptance` for {', '.join(drift['items'][:5])}. Fix the specification file, "
            f"then run `{sync}`."
        )
    elif why == "dependency":  # an edge nothing resolves: fix the plan file (or the specification) that names it
        waits = [f'step "{i.get("title", i["id"])}" waits on "{d}"' for i in rec["items"] for d in goal.unmet(i)]
        body = (
            f"Fix this in the plan file {plan} or the specification {path}: {'; '.join(waits[:3])}. Correct or "
            "remove that name in the step's `<!-- igx-after: ... -->` line, or state it in the specification's "
            "`Depends` grammar (task id, range, stage token, `before <ID>`, `soft:`). The step is not dispatched "
            "before. The next Stop re-reads both."
        )
    elif why == "path":
        body = (
            f"The plan {plan} names {path}, which cannot be taken (a task id already belongs to another specification, "
            "or the file is unreadable). Fix the specification files or the `Specification:` line. "
            "The next Stop re-reads it."
        )
    else:  # the pinned file is missing
        body = (
            f"The file {path} is missing. Restore it, or correct the `Specification:` path in the plan file {plan}. "
            "The next Stop re-reads both."
        )
    return head + body + tail


def _decide(
    rec: dict,
    gdir: Path,
    now: float,
    active: bool,
    view: HostView | None = None,
    slots: int | None = None,
    observed: list[dict] | None = None,
) -> Decision:
    """Observe the executors (unless the caller did, before counting slots), reclaim stale reservations, reconcile
    and apply; records the schedule diagnostics."""
    if observed is None:
        observed = observe(rec, view, now, gdir) if view is not None else []
    probes = local_probes(gdir, now)
    probes.slots = slots
    dropped = goal.reclaim_held(gdir, now, rec, probes.pid_alive)  # crashed, finished, never-started, taken-over
    if dropped:
        rec["reclaimed"] = {"at": now, "dropped": dropped}
    decision = reconcile(rec, probes, active)
    apply_actions(rec, decision.actions, gdir)
    rec["schedule"] = {
        **decision.schedule,
        "stale_reservations": [d["id"] for d in dropped],
        "observed": observed[:20],
        "waiting": waiting_on(rec)[:20],
        "wake": (rec["lease"].get("wakeup") or {}).get("id"),
        "outcome": decision.outcome,
        "reason": decision.reason,
        "at": round(now, 3),
    }
    return decision


def _judge(
    rec: dict,
    gdir: Path,
    now: float,
    active: bool,
    view: HostView | None = None,
    slots: int | None = None,
    observed: list[dict] | None = None,
) -> tuple[str | None, bool]:
    """Decide one goal: (refusal text or None, goal closed). The record only ever refuses; it never grants."""
    if rec["stopped"]:
        return None, False  # the Operator stop is sticky: never refused, never cleared here
    decision = _decide(rec, gdir, now, active, view, slots, observed)
    text: str | None = None
    if decision.refuse:
        text = _block_reason(rec, decision)
        if _last_refusal(rec, decision, now) and not rec["lease"].get("wakeup") and not decision.schedule.get("active"):
            text += " " + _WAKE_REASON.format(goal=rec["id"], interval=int(WAKE_INTERVAL // 60))  # bound reached next
    elif _needs_wakeup(rec, decision, active):
        text = _WAKE_REASON.format(goal=rec["id"], interval=int(WAKE_INTERVAL // 60))
        named = [f"{w['item']} on {w['on']} ({w['producer']})" for w in waiting_on(rec) if not w["signalled"]]
        text += f" Waiting: {'; '.join(named[:6])}." if named else ""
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
        record_refusal(rec, decision, now)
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


def _last_refusal(rec: dict, decision: Decision, now: float) -> bool:
    """This refusal is the last one ``REFUSAL_LIMIT`` allows for its key: with no executor running and no wake-up,
    nothing would resume the ready work after the next stop, so the refusal also asks for one wake-up."""
    prior = rec.get("refusal") or {}
    same = prior.get("key") == decision.key and now - float(prior.get("at") or 0) < REFUSAL_RESET
    return (int(prior.get("count") or 0) if same else 0) + 1 >= REFUSAL_LIMIT


def _recovery(rec: dict, decision: Decision) -> str:
    """Why an allowed Stop leaves an active goal that still needs work: ready work past the refusal bound, ready work
    that waits for resources, or a CI / merge wait that nothing will wake. ``""`` when the goal is not stranded."""
    if decision.outcome == "continue" and not decision.refuse:
        left = (decision.items or decision.derive)[:5]
        if not left and decision.accept:
            return "delivered work left unaccepted after the refusal bound: " + ", ".join(decision.accept[:5])
        return "ready work left after the refusal bound: " + ", ".join(left)
    wake = rec["lease"].get("wakeup")
    if (
        decision.outcome == "wait"
        and decision.waits in (["resources"], ["cooldown"])
        and (not wake or wake.get("id") == "none")
    ):
        what = "ready work waits for resources" if decision.waits == ["resources"] else "a block re-diagnosis is due"
        return f"{what} and no wake-up runs it"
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


def _workspace_path(raw: str) -> str:
    from urllib.parse import unquote, urlsplit  # noqa: PLC0415

    text = raw.strip()
    if text.startswith("file://"):
        text = unquote(urlsplit(text).path)
    if sys.platform == "win32" and len(text) >= 3 and text[0] == "/" and text[2] == ":":
        text = text[1:]
    return text


def is_cursor_payload(event: dict) -> bool:
    """A Cursor-native hook payload: a ``conversation_id`` and no Claude Code ``session_id``."""
    return bool(str(event.get("conversation_id") or "").strip()) and not str(event.get("session_id") or "").strip()


def cursor_event(event: dict) -> dict:
    """Claude Code shaped view of a Cursor payload: the conversation is the session (it owns the goal lease), the
    first workspace root is the cwd, ``loop_count > 0`` is ``stop_hook_active``, a sub-agent's ``subagent_id`` is its
    ``agent_id`` and its ``summary`` its last message. Other payloads are returned unchanged."""
    if not is_cursor_payload(event):
        return event
    out = dict(event)
    parent = str(event.get("parent_conversation_id") or "").strip()
    out["session_id"] = parent or str(event["conversation_id"]).strip()
    if not out.get("cwd"):
        for root in event.get("workspace_roots") or []:
            if isinstance(root, str) and root.strip() and Path(_workspace_path(root)).is_dir():
                out["cwd"] = _workspace_path(root)
                break
    if event.get("hook_event_name") == "stop":
        count = event.get("loop_count")
        out["stop_hook_active"] = isinstance(count, int) and count > 0
    if event.get("subagent_id") and not out.get("agent_id"):
        out["agent_id"] = str(event["subagent_id"])
        out.setdefault("agent_type", str(event.get("subagent_type") or ""))
        out.setdefault("last_assistant_message", str(event.get("summary") or ""))
    return out


def cursor_conversation_file(root: Path) -> Path:
    return root / ".tmp" / "session" / "cursor" / "conversation.json"


def note_cursor_conversation(payload: dict) -> None:
    """Remember the latest Cursor conversation of this workspace so ``igx_goal open --session`` can bind to it."""
    event = cursor_event(payload)
    root = _start_root(event)
    conv = str(payload.get("conversation_id") or "").strip()
    if root is None or not conv or event.get("parent_conversation_id"):
        return
    path = cursor_conversation_file(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"conversation_id": conv, "time": time.time()}), encoding="utf-8")


def live_stop(event: dict) -> dict | None:  # noqa: C901
    """Stop decision in mode ``on``: ``None`` allows; a ``{"decision": "block", ...}`` dict refuses this stop.

    Every not-done goal record owned by this session is reconciled, whoever created it (``igx_goal open``,
    ``import-plan`` or first use of the active-plan pointer). The plan file is merged into its record, never a rebuild.
    No pointer and no owned record: allow. A stopped goal, a non-owner and ``error`` / ``aborted`` are never refused;
    ``stop_hook_active`` is no exemption, ``REFUSAL_LIMIT`` per unchanged key bounds every refusal. Ownership is
    alias-aware (desktop and CLI ids of one session). The record grants nothing: it can only refuse.
    """
    native = is_cursor_payload(event)
    event = cursor_event(event)
    if native and str(event.get("status") or "").strip().lower() != "completed":
        event = {**event, "status": "aborted"}  # a Cursor stop that is not ``completed`` is never refused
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
    view = host_view(session) if session else HostView()
    with goal.locked(gdir):
        recs = {
            r["id"]: r
            for r in _records(gdir)
            if r.get("status") != "done" and goal.same_session(str(r["lease"].get("owner") or ""), session)
        }
        if owns_plan and plan is not None:
            try:
                _, prec = _plan_record(root, plan, session, now)
            except Exception as exc:  # noqa: BLE001 - one bad plan file affects only its own goal
                _live_log(root, {"time": now, "session": session, "reason": f"plan file unreadable: {plan}: {exc}"})
            else:
                recs[prec["id"]] = prec
                pointer_id = prec["id"]
        judged: list[tuple[dict, list[dict], list[dict] | None]] = []
        for rec in recs.values():  # observe every goal first: dead registrations must not hold slots
            held = [] if rec["id"] == pointer_id else _refresh(root, rec, session, now)  # each from its own plan file
            ids = {h["id"] for h in held}
            if rec.get("status") == "done" or (held and all(i["id"] in ids for i in rec["items"])):
                continue
            others = [r for r in recs.values() if r is not rec]
            seen = None if rec["stopped"] else observe(rec, view, now, gdir, STOP_GRACE, others)
            judged.append((rec, held, seen))
        live = [r for r in recs.values() if not r["stopped"]]  # a stopped goal's unseen registrations hold nothing
        slots = free_slots(live, view, executor_limit(root))  # one pool for all goals of the session
        for rec, held, seen in judged:
            ids = {h["id"] for h in held}
            text, closed = _judge(rec, gdir, now, active, view, slots, seen)
            if text:  # the slots this goal asks to fill are no longer free for the next goal
                slots = max(0, slots - len((rec.get("schedule") or {}).get("dispatch") or []))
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
            line["schedule"] = rec.get("schedule")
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


def task_state_for(cwd: Path, source: str, session: str = "") -> str | None:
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
    if session:  # another session's background work is not this session's to wait for or rerun
        found = [r for r in found if goal.same_session(str(r.get("session") or ""), session)]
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
    if plan is not None and _not_this_stop(root, payload, session):
        plan = None  # another session's active plan: never shown (or leased) as this session's goal
    if plan is not None:
        _, rec = _plan_record(root, plan, session, time.time())  # read only: nothing is saved
        specs = goal.plan_specs(plan.read_text(encoding="utf-8", errors="replace").splitlines())  # one rule, as import
        tail = f"plan: {plan}" + (f"; specification: {', '.join(p for p, _ in specs)}" if specs else "")
    else:
        records = [r for r in _records(goal.goals_dir(cwd=root)) if r.get("status") != "done"]
        owned = [r for r in records if goal.same_session(r["lease"]["owner"], session)]
        # a goal another (finished) session left stranded is shown to the next session: it is recoverable
        owned = owned or [r for r in records if r.get("recovery") and not r["stopped"]]
        if not owned:
            return ""
        rec, tail = owned[0], ""
    sched = [schedule_line(rec["schedule"])] if rec.get("schedule") else []  # the last reconcile, after a compaction
    lines = [*digest(rec)[:7], *sched, *([tail] if tail else [])]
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
            state = task_state_for(
                Path(str(payload.get("cwd") or Path.cwd())),
                str(payload.get("source")),
                str(payload.get("session_id") or ""),
            )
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
    flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if sys.platform == "win32" else 0
    subprocess.Popen(  # noqa: S603
        argv, cwd=main_dir if Path(main_dir).is_dir() else None, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags, close_fds=True,
    )  # fmt: skip


def settle_agent(payload: dict) -> list[str]:
    """SubagentStop: settle the running item whose producer is the finished sub-agent (the hand-back), then reconcile.

    ``DONE:`` in the sub-agent's last message makes the item ``delivered`` (the orchestrator verifies, publishes and
    accepts it; only ``done`` unblocks dependents), ``BLOCKED:`` makes it ``blocked``, anything else (no hand-back:
    the agent died or was cut off) ``failed`` with attempts + 1, retried by the usual bound; a turn that ended while a
    bounded command of the executor still works settles nothing (it reports when resumed). The producer is removed
    and the item's reservation released. An item registered with the agent id ``pending`` is matched when no item
    names this agent, only by an executor (``igx-implementer``) and, when the host shows it, only one it names;
    else the ready items the host record of an executor names (``Item:`` line, task ids). Every
    goal of the session is then reconciled (executors observed, stale reservations reclaimed, the schedule
    recorded); nothing here refuses. Returns the settled ``goal/item`` ids.
    """
    agent, session = str(payload.get("agent_id") or ""), str(payload.get("session_id") or "")
    root = _start_root(payload) if agent and session and goal.mode() != "off" else None
    if root is None:
        return []
    gdir, now = goal.goals_dir(cwd=root), time.time()
    settled: list[str] = []
    view = host_view(session)
    host_record = view.agents.get(agent)
    said = _tail_hand_back(host_record.path) if host_record is not None else ""  # the SubagentHandback message
    word = (_HAND_BACK.findall(said) or [""])[-1]
    if not word:
        said = str(payload.get("last_assistant_message") or "")
        verdicts = _HAND_BACK.findall(said)
        word = verdicts[-1] if verdicts else ""
    cause = _blocked_text(said) if word == "BLOCKED" else ""
    with goal.locked(gdir):
        owned = [
            r
            for r in _records(gdir)
            if r.get("status") != "done" and goal.same_session(str(r["lease"].get("owner") or ""), session)
        ]
        found = [
            (rec, i)
            for rec in owned
            for i in rec["items"]
            if i["state"] == "running" and "agent" in (i.get("producer") or {})
        ]
        named = [(r, i) for r, i in found if i["producer"]["agent"] == agent]
        host = view.agents.get(agent)
        kind = host.type if host is not None else str(payload.get("agent_type") or "")
        executor = kind in EXECUTOR_TYPES or (host is None and not kind)  # unknown type: the hand-back decides
        pending = [
            (r, i)
            for r, i in found
            if executor and i["producer"]["agent"] == "pending" and (host is None or i in _match([i], host))
        ]
        executor = executor and host is not None
        if host is not None:  # every pending item the executor names exactly was its own
            exact = [(r, i) for r, i in pending if i["id"] in host.refs]
            named, pending = named + exact, [p for p in pending if p not in exact]
        unregistered = [  # an executor the orchestrator never registered and no Stop observed: its prompt names it
            (rec, i) for rec in owned for i in (_match(_startable(rec, host, now, gdir), host) if executor else [])
        ]
        # its turn ended on a wait (``WAITING:``, or a command of its own still works): the event resumes it
        works = word == "WAITING" or (not word and host is not None and host.busy)
        targets = [] if works else named or pending[:1] or unregistered
        # a hand-back after its executor was settled: the result is kept when its own transcript records it
        late = _tail_verdict(host.path) if host is not None and not targets else ""
        if late == "DONE":
            for rec in owned:
                for item in rec["items"]:
                    since = float((item.get("settled_by") or {}).get("at") or now)
                    if now - host.silent > since and recover_hand_back(rec, item, agent, late, now):
                        settled.append(f"{rec['id']}/{item['id']}")
                        _live_log(root, {"time": now, "session": session, "goal": rec["id"], "item": item["id"],
                                         "agent": agent, "settled": "delivered", "late": True})  # fmt: skip
        for rec, item in targets:
            again = item["state"] != "running" and (item.get("settled_by") or {}).get("agent") == agent
            was = (item.get("reason") or item["state"]) if again else ""  # its own requeued item: resumed
            item.pop("producer", None)
            item.pop("recover", None)
            item.pop("rediagnose", None)
            item["settled_by"] = {"agent": agent, "at": now}
            if word == "DONE":
                item["state"] = "delivered"
                item["handed_back"] = {"agent": agent, "at": now}
                if was:
                    item["reason"] = f"late hand-back of executor {agent} recovered; was: {was}"
            elif word == "BLOCKED":
                item["state"], item["reason"] = "blocked", f"executor {agent} handed back BLOCKED"
                prev = item.get("block") or {}
                item["block"] = {
                    **block_cause(cause),
                    "at": now,
                    "fp": "",
                    "rediagnosed": prev.get("rediagnosed", 0),
                    "cycle": prev.get("cycle", 0),
                }  # a new hand-back text starts no new cycle
            else:
                item["state"], item["attempts"] = "failed", item.get("attempts", 0) + 1
                item["reason"] = f"executor {agent} ended without a hand-back"
            goal.release_held(gdir, f"{rec['id']}/{item['id']}")
            settled.append(f"{rec['id']}/{item['id']}")
            _live_log(root, {"time": now, "session": session, "goal": rec["id"], "item": item["id"], "agent": agent,
                             "settled": item["state"]})  # fmt: skip
        if host is not None and not works:
            host.finished = True  # it is stopping: the host may not have marked it yet, its slot is free
        seen = {  # before counting slots
            r["id"]: observe(r, view, now, gdir, siblings=[o for o in owned if o is not r])
            for r in owned
            if not r["stopped"]
        }
        slots = free_slots([r for r in owned if not r["stopped"]], view, executor_limit(root))
        touched = {s.split("/", 1)[0] for s in settled}
        for rec in owned:
            if rec["stopped"]:  # an Operator stop keeps the result but schedules nothing
                if rec["id"] in touched:
                    goal.save(gdir, rec)
                continue
            _decide(rec, gdir, now, False, view, slots, seen[rec["id"]])
            rec["lease"]["heartbeat"] = now
            goal.save(gdir, rec)
            _live_log(root, {"time": now, "session": session, "goal": rec["id"], "event": "subagent-stop",
                             "schedule": rec.get("schedule")})  # fmt: skip
    return settled


def status_view(rec: dict, gdir: Path, session: str = "", root: Path | None = None) -> dict:
    """``igx_goal status``: a read-only reconcile on a copy (executors observed, nothing saved or released)."""
    copy = json.loads(json.dumps(rec))
    now = time.time()
    view = host_view(session or copy["lease"]["owner"])
    owner = session or copy["lease"]["owner"]
    pool = [r for r in _records(gdir) if r.get("status") != "done" and r["id"] != copy["id"]
            and goal.same_session(str(r["lease"].get("owner") or ""), owner)]  # fmt: skip
    observe(copy, view, now, siblings=pool)
    probes = local_probes(gdir, now)
    probes.refresh_remote = lambda: False  # read-only: no fetch, no stamp
    live = [r for r in [copy, *pool] if not r["stopped"]]  # as Stop counts: stopped goals hold no slot
    probes.slots = free_slots(live, view, executor_limit(root))  # one pool for all goals of the session
    decision = reconcile(copy, probes)
    apply_actions(copy, decision.actions)
    copy["schedule"] = {**decision.schedule, "waiting": waiting_on(copy)[:20],
                        "wake": (copy["lease"].get("wakeup") or {}).get("id"),
                        "outcome": decision.outcome, "reason": decision.reason, "at": round(now, 3)}  # fmt: skip
    return {"digest": digest(copy), "schedule": copy["schedule"], "outcome": decision.outcome}


# uv never re-resolves uv.lock in an agent session: a stale lock fails the command instead of being rewritten and
# committed (an installed-package change is the Operator's). Claude Code sets the same in .claude/settings.json.
CURSOR_SESSION_ENV = {"UV_LOCKED": "1"}


def main(argv: list[str]) -> int:
    """Hook entry: ``session-start`` (SessionStart) and ``subagent-stop`` (SubagentStop); both fail open."""
    if os.environ.get("IGX_HOOKS", "").strip().lower() == "off":  # the sweep and the epoch reset run in every goal mode
        return 0
    if argv[1:2] == ["cursor-conversation"]:  # the conversation id `igx_goal open --session` binds a Cursor goal to
        root = _start_root({"cwd": os.getcwd()})
        try:
            note = json.loads(cursor_conversation_file(root).read_text(encoding="utf-8")) if root else {}
        except (OSError, ValueError):
            note = {}
        sys.stdout.write(str(note.get("conversation_id") or "") if isinstance(note, dict) else "")
        return 0
    try:
        raw = sys.stdin.read() or "{}"
        payload = json.loads(raw)
        payload = payload if isinstance(payload, dict) else {}
        native = is_cursor_payload(payload)
        if native:
            with contextlib.suppress(Exception):  # the conversation note is an extra
                note_cursor_conversation(payload)
            payload = cursor_event(payload)
        if argv[1:2] == ["session-start"]:
            out = session_start(payload)
            if native:  # Cursor takes the session env from here (Claude Code: .claude/settings.json "env")
                text = out["hookSpecificOutput"]["additionalContext"] if out else ""
                extra = {"additional_context": text} if text else {}
                sys.stdout.write(json.dumps({"env": CURSOR_SESSION_ENV, **extra}))
            elif out:
                sys.stdout.write(json.dumps(out))
        elif argv[1:2] == ["subagent-stop"]:
            with contextlib.suppress(Exception):  # settling is an extra: the worktree sweep must still run
                settle_agent(payload)
            sweep(payload)
        elif argv[1:2] == ["cursor-prompt"] and native:
            sys.stdout.write(json.dumps({"continue": True}))
    except Exception:  # noqa: BLE001, S110 - a hook must never fail the session
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
