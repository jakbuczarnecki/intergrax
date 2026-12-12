# © Artur Czarnecki. All rights reserved.
"""Shadow comparison report: new reconcile decision versus the old plan guard decision (standard library only).

Usage::

    python scripts/dev/agent_env_shadow_report.py --log live=<shadow-reconcile.jsonl> --log scripted=<file>
        --log replay=<file> [--explanations <reviewed.json>] [--skipped replay=<n>:<reason>] [--out <dir>]

Input: shadow logs written by ``igx_reconcile.shadow_stop`` (one JSON line per Stop event: ``old``, ``new``,
``agree``, ``reason``). The scenario driver and the replay add optional fields: ``row`` (state table row of plan
section 10.5), ``kind`` (``direct``: a reconcile call without an old-guard decision, never counted as agree or
diverge), ``model`` and ``label``. Every event is tagged with its source (live | scripted | replay).

Divergence: ``old != new`` on a compared event. A divergence is explained only by the reviewed JSON file given by
``--explanations``: ``{"<event id or group key>": {"class": "...", "text": "..."}}`` where the group key is
``<source>|<old>-><new>|<reason>|<scenario>`` (scenario: label without index, variant or time).
Nothing is ever explained automatically.

Quotas (plan 10.7): every state table row and every decision at least ``MIN_PER_KEY`` events, at least
``MIN_LIVE`` events from source live, both models present, at least ``MIN_TOTAL`` events. Exit 0 only when all
quotas are met and no divergence lacks an explanation; otherwise 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROWS = (
    "ready",
    "running",
    "dead-producer",
    "failed",
    "blocked",
    "waiting",
    "invalid-dependencies",
    "open-criteria",
)
DECISIONS = ("continue", "wait", "escalate", "verify-goal")
MODELS = ("sonnet", "fable")
MIN_PER_KEY = 5
MIN_LIVE = 60
MIN_TOTAL = 200
SOURCES = ("live", "scripted", "replay")


def outcome_of(event: dict) -> str:
    """Decision of plan 3.2 from the logged reason (``<outcome>: <text>``)."""
    return str(event.get("reason", "")).split(":", 1)[0].strip()


def infer_row(event: dict) -> str:
    """State table row of a logged reason; an explicit ``row`` field of the event wins. ``""`` when none applies."""
    if event.get("row"):
        return str(event["row"])
    reason = str(event.get("reason", ""))
    text = reason.split(":", 1)[1].strip() if ":" in reason else reason
    if text.startswith("no ready item"):
        for state in ("failed", "blocked"):
            if f":{state}" in text:
                return state
    rules = (
        ("ready item", "ready"),
        ("derive items from open criteria", "open-criteria"),
        ("live waits", "waiting"),
        ("Operator decision", "waiting"),
        ("resources", "ready"),
        ("unknown dependency", "invalid-dependencies"),
        ("cycle", "invalid-dependencies"),
    )
    for needle, row in rules:
        if needle in text:
            return row
    return ""


def event_id(source: str, event: dict) -> str:
    body = json.dumps({k: event[k] for k in sorted(event) if k != "id"}, sort_keys=True)
    return hashlib.sha1(f"{source}|{body}".encode()).hexdigest()[:12]  # noqa: S324 - identifier, not security


def label_stem(source: str, event: dict) -> str:
    """Scenario or plan of an event without its running index, variant and timestamp."""
    label = str(event.get("label", ""))
    if source == "replay":
        return label.split("@", 1)[0]
    return re.sub(r"#\d+$", "", label).replace("-v2", "")


def group_key(source: str, event: dict) -> str:
    return f"{source}|{event.get('old')}->{event.get('new')}|{event.get('reason')}|{label_stem(source, event)}"


def load_log(source: str, path: Path) -> list[dict]:
    """Events of one log, tagged with ``source`` and a stable ``id``; unreadable lines are skipped and counted."""
    events: list[dict] = []
    if not path.is_file():
        return events
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                data = json.loads(line)
            except ValueError:
                continue
            if isinstance(data, dict) and "new" in data:
                events.append({**data, "source": source, "id": event_id(source, data)})
    return events


def is_compared(event: dict) -> bool:
    return event.get("kind") != "direct" and event.get("old") in ("block", "allow")


def build(events: list[dict], explanations: dict, skipped: dict) -> dict:
    """Counts, quota table and divergence list for the events."""
    compared = [e for e in events if is_compared(e)]
    per_source = {
        s: {
            "events": sum(e["source"] == s for e in events),
            "compared": sum(e["source"] == s for e in compared),
            "agree": sum(e["source"] == s and e["old"] == e["new"] for e in compared),
            "diverge": sum(e["source"] == s and e["old"] != e["new"] for e in compared),
            "direct": sum(e["source"] == s and e.get("kind") == "direct" for e in events),
            "skipped": skipped.get(s, {}),
        }
        for s in SOURCES
    }
    rows = Counter(infer_row(e) for e in events if infer_row(e))
    decisions = Counter(outcome_of(e) for e in events)
    models = Counter(str(e["model"]) for e in events if e.get("model"))
    divergences = []
    for e in compared:
        if e["old"] == e["new"]:
            continue
        found = explanations.get(e["id"]) or explanations.get(group_key(e["source"], e))
        ok = isinstance(found, dict) and bool(str(found.get("text", "")).strip())
        divergences.append(
            {
                "id": e["id"],
                "source": e["source"],
                "old": e["old"],
                "new": e["new"],
                "reason": e.get("reason", ""),
                "group": group_key(e["source"], e),
                "session": e.get("session", ""),
                "label": e.get("label", ""),
                "explained": ok,
                "class": found.get("class", "") if ok else "",
                "explanation": found.get("text", "") if ok else "",
            }
        )
    quotas = {
        "total": {"have": len(events), "need": MIN_TOTAL},
        "live": {"have": per_source["live"]["events"], "need": MIN_LIVE},
        **{f"row:{r}": {"have": rows.get(r, 0), "need": MIN_PER_KEY} for r in ROWS},
        **{f"decision:{d}": {"have": decisions.get(d, 0), "need": MIN_PER_KEY} for d in DECISIONS},
        **{f"model:{m}": {"have": models.get(m, 0), "need": 1} for m in MODELS},
    }
    for q in quotas.values():
        q["met"] = q["have"] >= q["need"]
    return {
        "per_source": per_source,
        "rows": {r: rows.get(r, 0) for r in ROWS},
        "decisions": {d: decisions.get(d, 0) for d in DECISIONS},
        "other_decisions": {k: v for k, v in decisions.items() if k not in DECISIONS},
        "models": dict(models),
        "quotas": quotas,
        "unmet": [k for k, q in quotas.items() if not q["met"]],
        "divergences": divergences,
        "unexplained": [d["id"] for d in divergences if not d["explained"]],
        "ok": all(q["met"] for q in quotas.values()) and all(d["explained"] for d in divergences),
    }


def render(rep: dict) -> str:
    lines = ["# Shadow comparison report", "", "## Events per source", ""]
    lines += ["| source | events | compared | agree | diverge | direct | skipped |", "|---|---|---|---|---|---|---|"]
    for s, c in rep["per_source"].items():
        skip = ", ".join(f"{k}={v}" for k, v in c["skipped"].items()) or "-"
        lines.append(
            f"| {s} | {c['events']} | {c['compared']} | {c['agree']} | {c['diverge']} | {c['direct']} | {skip} |"
        )
    lines += ["", "## Quotas", "", "| quota | have | need | met |", "|---|---|---|---|"]
    lines += [f"| {k} | {q['have']} | {q['need']} | {'yes' if q['met'] else 'NO'} |" for k, q in rep["quotas"].items()]
    lines += ["", f"Unmet quotas: {', '.join(rep['unmet']) or 'none'}", "", "## Divergences", ""]
    if not rep["divergences"]:
        lines.append("none")
    for d in rep["divergences"]:
        lines.append(
            f"- `{d['id']}` [{d['source']}] old={d['old']} new={d['new']} reason=`{d['reason']}` "
            f"{d['label']} -> " + (f"EXPLAINED {d['class']}: {d['explanation']}" if d["explained"] else "UNEXPLAINED")
        )
    lines += [
        "",
        f"Unexplained divergences: {len(rep['unexplained'])}",
        f"Result: {'OK' if rep['ok'] else 'NOT OK'}",
        "",
    ]
    return "\n".join(lines)


def _pair(arg: str, sep: str = "=") -> tuple[str, str]:
    if sep not in arg:
        raise SystemExit(f"expected <name>{sep}<value>, got {arg!r}")
    name, value = arg.split(sep, 1)
    return name, value


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--log", action="append", default=[], help="<source>=<path> (source: live|scripted|replay)")
    ap.add_argument("--explanations", help="reviewed JSON file of divergence explanations")
    ap.add_argument("--skipped", action="append", default=[], help="<source>=<reason>:<count>")
    ap.add_argument("--out", help="directory for report.md and report.json")
    args = ap.parse_args(argv)
    events: list[dict] = []
    for item in args.log:
        source, path = _pair(item)
        if source not in SOURCES:
            raise SystemExit(f"unknown source {source!r}")
        events += load_log(source, Path(path))
    explanations = json.loads(Path(args.explanations).read_text(encoding="utf-8")) if args.explanations else {}
    skipped: dict[str, dict[str, int]] = {}
    for item in args.skipped:
        source, rest = _pair(item)
        reason, count = rest.rsplit(":", 1)
        skipped.setdefault(source, {})[reason] = int(count)
    rep = build(events, explanations, skipped)
    text = render(rep)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(text, encoding="utf-8")
        (out / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    sys.stdout.write(text)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
