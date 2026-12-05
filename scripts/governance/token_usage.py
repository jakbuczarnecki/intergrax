"""Deterministic token-usage analyser for local Claude Code transcripts (Intergrax T-IGX-103-A).

Adapted from the Motiva OS DEVOS-TOKEN-X analyser. Claude Code specific telemetry: it is an
optional operator tool, not part of the model-neutral DevOS / SDD contract.

Read-only. It parses the JSONL transcripts under ``~/.claude/projects`` and aggregates the
``usage`` blocks of assistant records, so that nobody has to feed a transcript to a language model
to learn where tokens go.

Measurement rules (each one fixes a way of over- or under-counting):

* An assistant message is streamed as several records that share ``message.id``; only the **last**
  record per id is counted (counting all of them inflated the total about 2x on real data).
* ``<synthetic>`` messages carry no real usage and are skipped.
* Thinking tokens are reported separately but already sit inside ``output_tokens``: they are never
  added to the output a second time.
* Cache reads, cache writes (split 5m / 1h) and uncached input are priced separately. Cache reads
  are **not** full-price input.
* Haiku 5.5 has a long-context tier above 100k input tokens; Sonnet and Opus 5.5 do not.
* A bounded time report filters individual deduplicated requests, not session start dates.
* A subagent transcript (``<session>/subagents/agent-*.jsonl``) is linked to its parent session;
  its ``agent-*.meta.json`` gives the agent type and the requested model.
* Planning cost of a main session = processed tokens before its first file edit or first
  ``Agent`` dispatch (a proxy for the cost of preparing the first task).
* Standard weighted tokens make reports comparable between tools: uncached input x1, cache read
  x0.1, cache write (5m and 1h) x1.25, output x5 (``WEIGHTS``). Thinking is inside output.
* ``--by-hour`` adds a table per local hour: total tokens, weighted tokens, calls and the average
  context per call (uncached input + cache read + cache write). Counts only, no content.
* Tool counters (``Read``, repeated ``Read`` of one path, hook refusals, ``Agent`` dispatches by
  type and model) are counts only; no path or text is reported.

API cost is an estimate at list prices. It is not the consumption of a subscription limit.

Privacy: the report holds only aggregates. No message text, no prompt and no file path of the
user's profile is written. Raw transcripts never leave the machine.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

MTOK = 1_000_000.0
HAIKU_LONG_CONTEXT_THRESHOLD = 100_000
COMPACTION_SUMMARY_TOKENS = 20_000
REAL_COMPACTION_DROP = 50_000

# USD per million tokens: input, cache write 5m, cache write 1h, cache read, output.
PRICES: dict[str, tuple[float, float, float, float, float]] = {
    "sonnet": (2.0, 2.5, 4.0, 0.10, 10.0),
    "opus": (4.0, 5.0, 8.0, 0.20, 20.0),
    "haiku": (0.10, 0.125, 0.20, 0.01, 0.50),
}
HAIKU_LONG_PRICES = (0.50, 0.625, 1.0, 0.05, 2.50)

# Standard weights relative to uncached input (T-IGX-103-C).
WEIGHTS: dict[str, float] = {"uncached_input": 1.0, "cache_read": 0.1, "cache_write": 1.25, "output": 5.0}

DEFAULT_THRESHOLDS = (150_000, 200_000, 250_000, 300_000, 500_000)


def model_family(model: str | None) -> str:
    """Map a model id such as ``claude-sonnet-5-5`` to ``sonnet`` / ``opus`` / ``haiku``."""
    name = (model or "").lower()
    for family in PRICES:
        if family in name:
            return family
    return "other"


@dataclass(slots=True)
class Request:
    """One deduplicated assistant message."""

    model: str
    uncached_input: int
    cache_write_5m: int
    cache_write_1h: int
    cache_read: int
    output: int
    thinking: int
    timestamp: str = ""
    message_id: str = ""

    @property
    def context(self) -> int:
        return self.uncached_input + self.cache_write_5m + self.cache_write_1h + self.cache_read

    @property
    def processed(self) -> int:
        return self.context + self.output

    @property
    def weighted(self) -> float:
        """Standard weighted tokens (see ``WEIGHTS``)."""
        return (
            self.uncached_input * WEIGHTS["uncached_input"]
            + self.cache_read * WEIGHTS["cache_read"]
            + (self.cache_write_5m + self.cache_write_1h) * WEIGHTS["cache_write"]
            + self.output * WEIGHTS["output"]
        )

    def cost_usd(self) -> float:
        family = model_family(self.model)
        if family == "other":
            return 0.0
        if family == "haiku" and self.context > HAIKU_LONG_CONTEXT_THRESHOLD:
            p_in, p_w5, p_w1, p_cr, p_out = HAIKU_LONG_PRICES
        else:
            p_in, p_w5, p_w1, p_cr, p_out = PRICES[family]
        return (
            self.uncached_input * p_in
            + self.cache_write_5m * p_w5
            + self.cache_write_1h * p_w1
            + self.cache_read * p_cr
            + self.output * p_out
        ) / MTOK


@dataclass(slots=True)
class Session:
    session_id: str
    parent_id: str | None
    project: str
    branch: str
    first_ts: str
    last_ts: str
    requests: list[Request] = field(default_factory=list)
    compactions: int = 0
    efforts: dict[str, int] = field(default_factory=dict)
    agent_type: str = ""
    requested_model: str = ""
    planning_processed: int | None = None
    tools: dict[str, int] = field(default_factory=dict)
    dispatches: dict[str, int] = field(default_factory=dict)
    root: str = ""

    @property
    def is_subagent(self) -> bool:
        return self.parent_id is not None

    @property
    def processed(self) -> int:
        return sum(r.processed for r in self.requests)

    @property
    def weighted(self) -> float:
        return sum(r.weighted for r in self.requests)


def _request_from_usage(model: str, usage: dict[str, Any]) -> Request:
    detail = usage.get("cache_creation") or {}
    total_write = int(usage.get("cache_creation_input_tokens") or 0)
    write_1h = int(detail.get("ephemeral_1h_input_tokens") or 0)
    write_5m = int(detail.get("ephemeral_5m_input_tokens") or 0)
    if write_1h + write_5m != total_write:
        # No (or inconsistent) split: treat the unsplit remainder as 5m, the cheaper tier.
        write_5m = max(total_write - write_1h, 0)
    return Request(
        model=model,
        uncached_input=int(usage.get("input_tokens") or 0),
        cache_write_5m=write_5m,
        cache_write_1h=write_1h,
        cache_read=int(usage.get("cache_read_input_tokens") or 0),
        output=int(usage.get("output_tokens") or 0),
        thinking=int((usage.get("output_tokens_details") or {}).get("thinking_tokens") or 0),
    )


def _time_bound(value: str, *, end: bool = False) -> datetime | None:
    """Dates include the entire UTC day; timestamps use a half-open interval."""
    if not value:
        return None
    if len(value) == 10:
        day = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
        return day + timedelta(days=1) if end else day
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("timestamp must include Z or a UTC offset")
    return stamp.astimezone(UTC)


def _inside_window(value: str, start: datetime | None, end: datetime | None) -> bool:
    if start is None and end is None:
        return True
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return False
    if stamp.tzinfo is None:
        return False
    return (start is None or stamp >= start) and (end is None or stamp < end)


def parse_transcript(
    path: Path,
    *,
    project: str = "",
    parent_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> Session:
    """Count each message once, using its first usage timestamp and final usage."""
    last_by_id: dict[str, Request] = {}
    order: list[str] = []
    first_by_id: dict[str, tuple[str, str]] = {}
    efforts: dict[str, int] = defaultdict(int)
    first_ts = last_ts = branch = ""
    compactions = 0
    tools: dict[str, int] = defaultdict(int)
    dispatches: dict[str, int] = defaultdict(int)
    read_paths: dict[str, int] = defaultdict(int)
    planning_mark: int | None = None  # number of distinct messages before the first edit/dispatch
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            ts = record.get("timestamp")
            if isinstance(ts, str):
                first_ts = first_ts or ts
                last_ts = ts
            branch = branch or str(record.get("gitBranch") or "")
            if (
                record.get("type") == "system"
                and record.get("subtype") == "compact_boundary"
                and _inside_window(str(ts or ""), start, end)
            ):
                compactions += 1
            if record.get("type") == "user" and _inside_window(str(ts or ""), start, end):
                _count_refusals(record, tools)
            if record.get("type") != "assistant":
                continue
            message = record.get("message") or {}
            if _inside_window(str(ts or ""), start, end):
                for item in message.get("content") or []:
                    if not isinstance(item, dict) or item.get("type") != "tool_use":
                        continue
                    name = str(item.get("name") or "")
                    data = item.get("input") if isinstance(item.get("input"), dict) else {}
                    tools[name] += 1
                    if name == "Read":
                        target = str(data.get("file_path") or "")
                        read_paths[target] += 1
                        if read_paths[target] > 1:
                            tools["Read.repeat"] += 1
                    if name in ("Agent", "Task"):
                        kind = str(data.get("subagent_type") or "default")
                        dispatches[f"{kind}:{data.get('model') or 'unset'}"] += 1
                    if planning_mark is None and name in EDIT_OR_DISPATCH:
                        current = str(message.get("id") or record.get("uuid") or "")
                        planning_mark = len(order) + (0 if current in last_by_id else 1)
            model = message.get("model")
            usage = message.get("usage")
            if not usage or not model or model == "<synthetic>":
                continue
            key = str(message.get("id") or record.get("uuid") or len(order))
            if key not in last_by_id:
                order.append(key)
                first_by_id[key] = (str(ts or ""), str(record.get("effort")))
            request = _request_from_usage(str(model), usage)
            request.timestamp = first_by_id[key][0]
            request.message_id = str(message.get("id") or "")
            last_by_id[key] = request
    selected = [key for key in order if _inside_window(first_by_id[key][0], start, end)]
    for key in selected:
        efforts[first_by_id[key][1]] += 1
    planning = None
    if planning_mark is not None:
        planning = sum(last_by_id[k].processed for k in order[:planning_mark] if k in selected)
    if start is not None or end is not None:
        timestamps = [datetime.fromisoformat(first_by_id[key][0]).astimezone(UTC).isoformat() for key in selected]
        first_ts = min(timestamps, default="")
        last_ts = max(timestamps, default="")
    return Session(
        session_id=path.stem,
        parent_id=parent_id,
        project=project,
        branch=branch,
        first_ts=first_ts,
        last_ts=last_ts,
        requests=[last_by_id[k] for k in selected],
        compactions=compactions,
        efforts=dict(efforts),
        planning_processed=planning,
        tools=dict(tools),
        dispatches=dict(dispatches),
    )


EDIT_OR_DISPATCH = frozenset({"Edit", "Write", "NotebookEdit", "Agent", "Task"})
REFUSAL_MARKERS = ("hook error", "hook blocked", "blocked by hook")


def _count_refusals(record: dict[str, Any], tools: dict[str, int]) -> None:
    """Count tool results refused by a PreToolUse hook (read guard, bash guard)."""
    content = (record.get("message") or {}).get("content")
    if not isinstance(content, list):
        return
    for item in content:
        if not isinstance(item, dict) or item.get("type") != "tool_result":
            continue
        if not item.get("is_error"):
            continue
        text = item.get("content")
        text = text if isinstance(text, str) else json.dumps(text)[:2000]
        if any(marker in text.lower() for marker in REFUSAL_MARKERS):
            tools["hook.refusal"] += 1


def subagent_meta(path: Path) -> tuple[str, str]:
    """``(agent_type, requested_model)`` from the ``.meta.json`` next to a subagent transcript."""
    meta = path.with_name(path.stem + ".meta.json")
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "", ""
    if not isinstance(data, dict):
        return "", ""
    return str(data.get("agentType") or ""), str(data.get("model") or "")


def default_roots() -> list[tuple[str, Path]]:
    """Labelled default transcript roots (T-IGX-103-B).

    ``default`` = ``~/.claude/projects``; ``config-dir`` = ``$CLAUDE_CONFIG_DIR/projects`` when set;
    ``desktop:<profile>`` = every existing ``%LOCALAPPDATA%/ClaudeDesktopProfiles/*/code/projects``.
    Paths are de-duplicated by resolved location; labels never contain a full path.
    """
    candidates: list[tuple[str, Path]] = [("default", Path.home() / ".claude" / "projects")]
    config = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    if config:
        candidates.append(("config-dir", Path(config) / "projects"))
    local = os.environ.get("LOCALAPPDATA", "").strip()
    if local:
        profiles = Path(local) / "ClaudeDesktopProfiles"
        try:
            found = sorted(p for p in profiles.glob("*/code/projects") if p.is_dir())
        except OSError:
            found = []
        candidates.extend((f"desktop:{p.parent.parent.name}", p) for p in found)
    return _dedupe_roots(candidates)


def _dedupe_roots(candidates: Iterable[tuple[str, Path]]) -> list[tuple[str, Path]]:
    seen: set[str] = set()
    roots: list[tuple[str, Path]] = []
    for label, path in candidates:
        try:
            key = os.path.normcase(str(path.resolve()))
        except OSError:
            key = os.path.normcase(str(path))
        if key not in seen:
            seen.add(key)
            roots.append((label, path))
    return roots


def resolve_roots(projects_dirs: Sequence[Path] | None) -> list[tuple[str, Path]]:
    """Explicit ``--projects-dir`` values replace the defaults; they are labelled ``dir1``, ``dir2``..."""
    if projects_dirs:
        return _dedupe_roots((f"dir{i}", Path(p)) for i, p in enumerate(projects_dirs, 1))
    return default_roots()


def iter_transcripts(
    projects_dir: Path, *, include: str = "", exclude: str = ""
) -> Iterator[tuple[Path, str, str | None]]:
    """Yield ``(path, project_label, parent_session_id)`` for every matching transcript."""
    for project_dir in sorted(p for p in projects_dir.iterdir() if p.is_dir()):
        name = project_dir.name
        if include and include.lower() not in name.lower():
            continue
        if exclude and exclude.lower() in name.lower():
            continue
        for path in sorted(project_dir.rglob("*.jsonl")):
            parts = path.relative_to(project_dir).parts
            parent = parts[0] if len(parts) >= 3 and parts[1] == "subagents" else None
            yield path, name, parent


def collect_roots(roots: Iterable[tuple[str, Path]], **kwargs: Any) -> list[Session]:
    """``collect`` over several labelled roots; each session records its root label."""
    sessions: list[Session] = []
    for label, path in roots:
        if path.is_dir():
            sessions.extend(collect(path, root_label=label, **kwargs))
    return sessions


def collect(
    projects_dir: Path,
    *,
    include: str = "",
    exclude: str = "",
    since: str = "",
    until: str = "",
    root_label: str = "",
) -> list[Session]:
    start, end = _time_bound(since), _time_bound(until, end=True)
    if start is not None and end is not None and start >= end:
        raise ValueError("since must precede the end of until")
    sessions: list[Session] = []
    parent_branches: dict[tuple[str, str], str] = {}
    for path, project, parent in iter_transcripts(projects_dir, include=include, exclude=exclude):
        session = parse_transcript(path, project=project, parent_id=parent, start=start, end=end)
        session.root = root_label
        if session.is_subagent:
            session.agent_type, session.requested_model = subagent_meta(path)
        else:
            parent_branches[(project, session.session_id)] = session.branch
        if session.requests:
            sessions.append(session)
    # A resumed subagent may be in the window even when its parent has no requests in it.
    for session in sessions:
        if session.is_subagent and not session.branch:
            session.branch = parent_branches.get((session.project, session.parent_id or ""), "")
    return sessions


def simulate_threshold(contexts: Iterable[list[int]], threshold: int) -> tuple[int, int]:
    """Estimate context tokens read with auto-compaction forced at ``threshold``.

    Per main session the real context growth deltas are replayed; real compactions (a drop of more
    than 50k) do not count as growth; when the simulated context passes the threshold it falls
    back to the base plus a summary and pays one cache rebuild (counted as two reads). It is an
    estimate: it ignores re-reads after a compaction and lost detail.
    """
    real_total = 0
    simulated_total = 0
    for series in contexts:
        if len(series) < 4:
            continue
        base = series[0]
        current = base
        previous = base
        real_total += sum(series)
        simulated_total += base
        for value in series[1:]:
            delta = value - previous
            previous = value
            if delta < -REAL_COMPACTION_DROP:
                delta = 0
            current += delta
            if current > threshold:
                current = base + COMPACTION_SUMMARY_TOKENS
                simulated_total += base * 2
            simulated_total += current
    return real_total, simulated_total


def _bucket_shares(requests: list[Request]) -> list[dict[str, Any]]:
    edges = [(0, 50_000), (50_000, 100_000), (100_000, 200_000), (200_000, 400_000)]
    edges.append((400_000, 10**12))
    total = sum(r.context for r in requests) or 1
    rows: list[dict[str, Any]] = []
    for low, high in edges:
        picked = [r for r in requests if low <= r.context < high]
        rows.append(
            {
                "from_k": low // 1000,
                "to_k": None if high >= 10**12 else high // 1000,
                "requests": len(picked),
                "share_of_context_read": round(sum(r.context for r in picked) / total, 4),
            }
        )
    return rows


def branch_costs(sessions: list[Session]) -> dict[str, float]:
    """API cost per git branch; a subagent is attributed to the branch of its parent session."""
    branch_of = {s.session_id: s.branch for s in sessions if not s.is_subagent}
    costs: dict[str, float] = defaultdict(float)
    for s in sessions:
        branch = s.branch or branch_of.get(s.parent_id or "", "")
        if branch:
            costs[branch] += sum(r.cost_usd() for r in s.requests)
    return dict(costs)


def _quantiles(values: list[float]) -> dict[str, float] | None:
    if len(values) < 2:
        return None
    cuts = statistics.quantiles(values, n=20, method="inclusive")
    return {
        "n": len(values),
        "p50": round(cuts[9], 2),
        "p75": round(cuts[14], 2),
        "p90": round(cuts[17], 2),
    }


def branch_report(sessions: list[Session], branch: str) -> dict[str, Any]:
    """Cost of one task (git branch) across all its sessions. A report, not a limit."""
    branch_of = {s.session_id: s.branch for s in sessions if not s.is_subagent}
    picked = [s for s in sessions if (s.branch or branch_of.get(s.parent_id or "", "")) == branch]
    cost = sum(r.cost_usd() for s in picked for r in s.requests)
    return {
        "branch": branch,
        "sessions": len([s for s in picked if not s.is_subagent]),
        "subagents": len([s for s in picked if s.is_subagent]),
        "turns": sum(len(s.requests) for s in picked),
        "processed_mtok": round(sum(s.processed for s in picked) / MTOK, 2),
        "cost_usd": round(cost, 2),
    }


def render_branch_report(report: dict[str, Any]) -> str:
    return (
        f"Branch {report['branch']}: {report['sessions']} sessions + {report['subagents']} "
        f"subagents, {report['turns']} turns, estimated API cost ${report['cost_usd']}\n"
    )


def _merge_counts(items: Iterable[dict[str, int]]) -> dict[str, int]:
    merged: dict[str, int] = defaultdict(int)
    for item in items:
        for key, value in item.items():
            merged[key] += value
    return dict(sorted(merged.items(), key=lambda kv: -kv[1]))


def _median(values: list[int]) -> int | None:
    return int(statistics.median(values)) if values else None


def by_hour(sessions: list[Session]) -> list[dict[str, Any]]:
    """Totals per local hour of the request timestamp; aggregates only."""
    rows: dict[str, dict[str, int | float]] = {}
    for s in sessions:
        for r in s.requests:
            if not r.timestamp:
                continue
            try:
                stamp = datetime.fromisoformat(r.timestamp).astimezone()
            except ValueError:
                continue
            row = rows.setdefault(
                stamp.strftime("%Y-%m-%d %H:00"), {"tokens": 0, "weighted": 0.0, "calls": 0, "context": 0}
            )
            row["tokens"] += r.processed
            row["weighted"] += r.weighted
            row["calls"] += 1
            row["context"] += r.context
    return [
        {
            "hour": hour,
            "tokens": int(row["tokens"]),
            "weighted_tokens": round(row["weighted"]),
            "calls": int(row["calls"]),
            "avg_context": round(row["context"] / row["calls"]),
        }
        for hour, row in sorted(rows.items())
    ]


def aggregate(
    sessions: list[Session], thresholds: Iterable[int] = DEFAULT_THRESHOLDS, *, hourly: bool = False
) -> dict[str, Any]:
    """Build the anonymised aggregate report."""
    mains = [s for s in sessions if not s.is_subagent]
    subs = [s for s in sessions if s.is_subagent]
    by_model_role: dict[str, dict[str, float]] = {}
    for role, group in (("main", mains), ("sub", subs)):
        for s in group:
            for r in s.requests:
                row = by_model_role.setdefault(
                    f"{model_family(r.model)}:{role}",
                    {
                        "requests": 0,
                        "uncached_input": 0,
                        "cache_write": 0,
                        "cache_read": 0,
                        "output": 0,
                        "thinking": 0,
                        "cost_usd": 0.0,
                    },
                )
                row["requests"] += 1
                row["uncached_input"] += r.uncached_input
                row["cache_write"] += r.cache_write_5m + r.cache_write_1h
                row["cache_read"] += r.cache_read
                row["output"] += r.output
                row["thinking"] += r.thinking
                row["cost_usd"] += r.cost_usd()
    all_requests = [r for s in sessions for r in s.requests]
    main_processed = sorted(s.processed for s in mains)
    concentration: dict[str, float] = {}
    for share in (0.1, 0.2, 0.5):
        n = max(1, int(len(main_processed) * share)) if main_processed else 0
        top = sum(main_processed[-n:]) if n else 0
        concentration[f"top_{int(share * 100)}pct_sessions"] = round(top / (sum(main_processed) or 1), 4)
    series = [[r.context for r in s.requests] for s in mains]
    forced: dict[str, float] = {}
    for threshold in thresholds:
        real, simulated = simulate_threshold(series, threshold)
        forced[f"{threshold // 1000}k"] = round(1 - simulated / real, 4) if real else 0.0
    return {
        "schema": "token_usage_v1",
        "sessions": {"main": len(mains), "subagent": len(subs)},
        "sessions_by_root": _by_root(sessions),
        "period": {
            "first": min((s.first_ts for s in sessions), default=""),
            "last": max((s.last_ts for s in sessions), default=""),
        },
        "totals_tokens": {
            "requests": len(all_requests),
            "uncached_input": sum(r.uncached_input for r in all_requests),
            "cache_write": sum(r.cache_write_5m + r.cache_write_1h for r in all_requests),
            "cache_read": sum(r.cache_read for r in all_requests),
            "output": sum(r.output for r in all_requests),
            "thinking_inside_output": sum(r.thinking for r in all_requests),
            "processed": sum(r.processed for r in all_requests),
            "weighted": round(sum(r.weighted for r in all_requests)),
        },
        "totals_mtok": {
            "uncached_input": round(sum(r.uncached_input for r in all_requests) / MTOK, 3),
            "cache_write": round(sum(r.cache_write_5m + r.cache_write_1h for r in all_requests) / MTOK, 2),
            "cache_read": round(sum(r.cache_read for r in all_requests) / MTOK, 1),
            "output": round(sum(r.output for r in all_requests) / MTOK, 2),
            "thinking_inside_output": round(sum(r.thinking for r in all_requests) / MTOK, 2),
            "processed": round(sum(r.processed for r in all_requests) / MTOK, 1),
            "weighted": round(sum(r.weighted for r in all_requests) / MTOK, 2),
        },
        "weights": WEIGHTS,
        "weighted_by_root": _weighted_by_root(sessions),
        "estimated_api_cost_usd": round(sum(r.cost_usd() for r in all_requests), 2),
        "by_model_role": {k: {a: round(b, 3) for a, b in v.items()} for k, v in sorted(by_model_role.items())},
        "context_buckets": _bucket_shares(all_requests),
        "concentration_main": concentration,
        "start_context_median": {
            "main": _median([s.requests[0].context for s in mains]),
            "subagent": _median([s.requests[0].context for s in subs]),
        },
        "max_context_median_main": _median([max(r.context for r in s.requests) for s in mains]),
        "compactions": sum(s.compactions for s in sessions),
        "turns_median_main": _median([len(s.requests) for s in mains]),
        "effort_main": _merge_counts(s.efforts for s in mains),
        "effort_subagent": _merge_counts(s.efforts for s in subs),
        "forced_compaction_estimate_reduction": forced,
        "branch_cost_usd": _quantiles(list(branch_costs(sessions).values())),
        "planning_processed_median_main": _median(
            [s.planning_processed for s in mains if s.planning_processed is not None]
        ),
        "tools_main": _merge_counts(s.tools for s in mains),
        "tools_subagent": _merge_counts(s.tools for s in subs),
        "dispatches": _merge_counts(s.dispatches for s in mains),
        "by_agent_type": _by_agent_type(subs),
        "top_sessions": top_sessions(sessions),
        **({"by_hour": by_hour(sessions)} if hourly else {}),
    }


def _by_root(sessions: list[Session]) -> dict[str, dict[str, int]]:
    """Session counts per root label (label only, never a path)."""
    out: dict[str, dict[str, int]] = {}
    for s in sessions:
        row = out.setdefault(s.root or "default", {"main": 0, "subagent": 0})
        row["subagent" if s.is_subagent else "main"] += 1
    return dict(sorted(out.items()))


def _weighted_by_root(sessions: list[Session]) -> dict[str, int]:
    """Standard weighted tokens per root label (label only, never a path)."""
    out: dict[str, float] = defaultdict(float)
    for s in sessions:
        out[s.root or "default"] += s.weighted
    return {k: round(v) for k, v in sorted(out.items())}


def _by_agent_type(subs: list[Session]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for s in subs:
        row = rows.setdefault(
            s.agent_type or "unknown",
            {"runs": 0, "processed": 0, "cost_usd": 0.0, "models": {}, "requested": {}},
        )
        row["runs"] += 1
        row["processed"] += s.processed
        row["cost_usd"] = round(row["cost_usd"] + sum(r.cost_usd() for r in s.requests), 3)
        for r in s.requests[:1]:
            fam = model_family(r.model)
            row["models"][fam] = row["models"].get(fam, 0) + 1
        req = s.requested_model or "unset"
        row["requested"][req] = row["requested"].get(req, 0) + 1
    return dict(sorted(rows.items(), key=lambda kv: -kv[1]["processed"]))


def top_sessions(sessions: list[Session], limit: int = 10) -> list[dict[str, Any]]:
    """Most expensive main sessions with their subagents rolled in. Ids are shortened."""
    children: dict[str, list[Session]] = defaultdict(list)
    for s in sessions:
        if s.is_subagent:
            children[s.parent_id or ""].append(s)
    rows = []
    for s in sessions:
        if s.is_subagent:
            continue
        subs = children.get(s.session_id, [])
        own = sum(r.cost_usd() for r in s.requests)
        sub_cost = sum(r.cost_usd() for c in subs for r in c.requests)
        rows.append(
            {
                "session": s.session_id[:8],
                "branch": s.branch,
                "first": s.first_ts[:16],
                "last": s.last_ts[:16],
                "requests": len(s.requests),
                "main_model": _main_family(s),
                "processed_mtok": round((s.processed + sum(c.processed for c in subs)) / MTOK, 2),
                "weighted_mtok": round((s.weighted + sum(c.weighted for c in subs)) / MTOK, 2),
                "cost_usd": round(own + sub_cost, 2),
                "subagent_share": round(sub_cost / ((own + sub_cost) or 1), 3),
                "subagents": len(subs),
                "start_context": s.requests[0].context if s.requests else None,
                "max_context": max((r.context for r in s.requests), default=None),
                "planning_processed": s.planning_processed,
                "compactions": s.compactions,
            }
        )
    rows.sort(key=lambda row: -row["cost_usd"])
    return rows[:limit]


def _main_family(session: Session) -> str:
    counts: dict[str, int] = defaultdict(int)
    for r in session.requests:
        counts[model_family(r.model)] += 1
    return max(counts, key=lambda k: counts[k]) if counts else "none"


def render_markdown(report: dict[str, Any]) -> str:
    t = report["totals_mtok"]
    lines = [
        "# Token usage (token_usage_v1)",
        "",
        f"Sessions: {report['sessions']['main']} main, {report['sessions']['subagent']} subagent. "
        f"Period: {report['period']['first'][:10]} - {report['period']['last'][:10]}.",
        "Roots: " + ", ".join(f"{k} {v['main']}+{v['subagent']}" for k, v in report["sessions_by_root"].items()) + ".",
        "",
        f"Processed {t['processed']} Mtok: uncached {t['uncached_input']}, cache write "
        f"{t['cache_write']}, cache read {t['cache_read']}, output {t['output']} "
        f"(thinking inside output {t['thinking_inside_output']}).",
        f"Standard weighted tokens: {t['weighted']} Mtok (uncached input x{WEIGHTS['uncached_input']:g}, "
        f"cache read x{WEIGHTS['cache_read']:g}, cache write x{WEIGHTS['cache_write']:g}, "
        f"output x{WEIGHTS['output']:g}); use these weights to compare reports.",
        "By root (weighted tokens): " + ", ".join(f"{k} {v}" for k, v in report["weighted_by_root"].items()) + ".",
        f"Estimated API cost at list prices: ${report['estimated_api_cost_usd']}. This is not subscription limit use.",
        "",
        "## Cost by model and role",
    ]
    for key, row in report["by_model_role"].items():
        lines.append(
            f"- {key}: ${row['cost_usd']:.0f}, cache read {row['cache_read'] / MTOK:.0f} Mtok, "
            f"output {row['output'] / MTOK:.1f} Mtok"
        )
    lines += ["", "## Context size of requests (share of context tokens read)"]
    for b in report["context_buckets"]:
        upper = "inf" if b["to_k"] is None else f"{b['to_k']}k"
        lines.append(f"- {b['from_k']}k-{upper}: {b['requests']} requests, {b['share_of_context_read']:.0%}")
    lines += ["", "## Subagents by type (requested model -> first request model family)"]
    for key, row in report["by_agent_type"].items():
        lines.append(
            f"- {key}: {row['runs']} runs, ${row['cost_usd']:.2f}, requested {row['requested']}, actual {row['models']}"
        )
    lines += ["", "## Most expensive main sessions (subagents rolled in)"]
    for row in report["top_sessions"]:
        lines.append(
            f"- {row['session']} {row['branch']} {row['first']}..{row['last'][11:]} "
            f"{row['main_model']}: ${row['cost_usd']}, {row['requests']} req, "
            f"start {row['start_context']}, max {row['max_context']}, "
            f"planning {row['planning_processed']}, subagents {row['subagents']} "
            f"({row['subagent_share']:.0%}), compactions {row['compactions']}"
        )
    lines += ["", f"Tools (main): {report['tools_main']}", f"Dispatches: {report['dispatches']}"]
    lines += ["", "## Forced compaction, estimated reduction of context read (main sessions)"]
    for key, value in report["forced_compaction_estimate_reduction"].items():
        lines.append(f"- at {key}: {value:.0%}")
    if "by_hour" in report:
        lines += [
            "",
            "## By local hour (average context = uncached input + cache read + cache write per call)",
            "| Hour | Tokens | Weighted tokens | Calls | Average context |",
            "|---|---|---|---|---|",
        ]
        for row in report["by_hour"]:
            lines.append(
                f"| {row['hour']} | {row['tokens']} | {row['weighted_tokens']} | {row['calls']} | "
                f"{row['avg_context']} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate Claude Code token usage (read-only).")
    parser.add_argument(
        "--projects-dir",
        type=Path,
        action="append",
        default=None,
        help="transcripts root; repeatable; replaces the defaults (~/.claude, CLAUDE_CONFIG_DIR, Desktop profiles)",
    )
    parser.add_argument("--include", default="intergrax", help="substring a project dir must contain")
    parser.add_argument("--exclude", default="", help="substring that excludes a dir")
    parser.add_argument("--since", default="", help="UTC date (inclusive) or ISO timestamp with offset (inclusive)")
    parser.add_argument("--until", default="", help="UTC date (inclusive) or ISO timestamp with offset (exclusive)")
    parser.add_argument("--out-dir", type=Path, default=None, help="write token_usage.json/.md here")
    parser.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    parser.add_argument("--by-hour", action="store_true", help="add a table per local hour (tokens, calls, context)")
    parser.add_argument("--branch", default="", help="report the cost of one task (git branch)")
    args = parser.parse_args(argv)
    with contextlib.suppress(AttributeError, ValueError):  # non-ASCII text on Windows consoles
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    roots = resolve_roots(args.projects_dir)
    if not any(path.is_dir() for _, path in roots):
        print("no transcripts directory: " + ", ".join(label for label, _ in roots), file=sys.stderr)
        return 2
    sessions = collect_roots(
        roots,
        include=args.include,
        exclude=args.exclude,
        since=args.since,
        until=args.until,
    )
    if not sessions:
        print("no sessions with usage data matched", file=sys.stderr)
        return 1
    if args.branch:
        one = branch_report(sessions, args.branch)
        print(json.dumps(one, indent=2) if args.json else render_branch_report(one), end="")
        return 0
    report = aggregate(sessions, hourly=args.by_hour)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "token_usage.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (args.out_dir / "token_usage.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2) if args.json else render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
