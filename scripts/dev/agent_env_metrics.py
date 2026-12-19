# © Artur Czarnecki. All rights reserved.
"""Baseline metrics of agent sessions from Claude Code transcripts (read-only, standard library only).

Usage::

    python scripts/dev/agent_env_metrics.py [--dir <transcripts>] [--since YYYY-MM-DD] [--until YYYY-MM-DD]
        [--prs 1375,1377] [--goal-record <file.json>] [--out <dir>]

Input: a directory of ``<session>.jsonl`` transcripts, with sub-agent transcripts under
``<session>/subagents/*.jsonl``. Default: the project directory of this checkout under the Claude profile
(``CLAUDE_CONFIG_DIR`` or ``~/.claude``). ``--since``/``--until`` are inclusive UTC dates and filter events.
Output: JSON on stdout (or ``<out>/metrics.json`` and ``<out>/metrics.txt`` with ``--out``) and a short table.

Per session and in total: turns (distinct API responses of the main session), input, cache-creation,
cache-read and output tokens (main session and sub-agents apart), cache-read per main turn, compactions,
Operator-typed messages (tool results, hook and system text and sub-agent hand-backs are excluded),
``WAITING:`` / ``ESCALATION`` / ``PLAN COMPLETE`` lines of the agent, sleep-loop commands (the detector of
``igx_wait_guard``), pytest invocations with the test-overlap ratio (an invocation whose targets equal or lie
inside an earlier one of the same transcript with the same selection options and no edit in between), and
wall-clock and active time. Per merged item (``--prs`` or ``--goal-record``): tokens, wall-clock and Operator
interventions of the window of the session that opened the PR (from its previous PR link, or its start, to the
PR link). Message contents are never written to the output.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.hooks import igx_wait_guard  # noqa: E402

ACTIVE_GAP_S = 300
SHELL_TOOLS = {"Bash", "PowerShell"}
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
KEPT_TYPES = {"pr-link", "assistant", "user", "system"}
_TYPE = re.compile(r'\{"type":"([^"]+)"')
_INJECTED = (
    "<system-reminder",
    "<task-notification",
    "<local-command",
    "Stop hook feedback",
    "This session is being continued",
    "[Request interrupted",
    "Caveat:",
    "<user-prompt-submit-hook",
)
_TREE_CHANGE = re.compile(
    r"(?<![\w.-])(?:git\s+(?:-C\s+\S+\s+)?(?:checkout|merge|pull|rebase|reset|apply|stash|cherry-pick|restore|am)\b"
    r"|sed\s+-i|ruff\s+(?:format|check\s+--fix))"
)
_MARKERS = {
    "waiting": re.compile(r"(?m)^\s*(?:[*_`>#-]+\s*)?WAITING:"),
    "escalation": re.compile(r"(?m)^\s*(?:[*_`>#-]+\s*)?ESCALATION\b"),
    "plan_complete": re.compile(r"(?m)^\s*(?:[*_`>#-]+\s*)?PLAN COMPLETE\b"),
}
_VALUE_OPTIONS = {
    "-k", "-m", "-p", "-o", "-c", "-W", "--rootdir", "--ignore", "--ignore-glob", "--deselect", "--maxfail",
    "--tb", "--durations", "--junitxml", "--basetemp", "--confcutdir", "--import-mode", "--log-level",
}  # fmt: skip
_SELECTION = {"-k", "-m", "--lf", "--ff", "--last-failed", "--failed-first", "--deselect", "--ignore"}
_USAGE_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


def parse_time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None


@dataclass
class Run:
    at: datetime
    targets: frozenset[str]
    options: frozenset[str]
    epoch: int


@dataclass
class Stream:
    """The events of one transcript file that matter for the metrics (no message contents)."""

    path: Path
    sidechain: bool
    times: list[datetime] = field(default_factory=list)
    usage: dict[str, tuple[datetime, dict[str, int]]] = field(default_factory=dict)
    operator: list[datetime] = field(default_factory=list)
    compactions: list[datetime] = field(default_factory=list)
    markers: list[tuple[datetime, str]] = field(default_factory=list)
    sleep_loops: list[datetime] = field(default_factory=list)
    pytest_runs: list[Run] = field(default_factory=list)
    pr_links: list[tuple[datetime, int]] = field(default_factory=list)
    edits: int = 0


def _segments(command: str) -> Iterator[list[str]]:
    for part in re.split(r"&&|\|\||;|\n|\|", command):
        try:
            tokens = shlex.split(part, posix=True)
        except ValueError:
            tokens = part.split()
        cut = [i for i, token in enumerate(tokens) if re.match(r"^\d*>", token) or token in {"<", "2>&1"}]
        yield tokens[: cut[0]] if cut else tokens


def pytest_targets(command: str) -> list[tuple[frozenset[str], frozenset[str]]]:
    """(targets, selection options) of every pytest invocation in ``command``."""
    found: list[tuple[frozenset[str], frozenset[str]]] = []
    for tokens in _segments(command):
        head = tokens[:8]
        if "pytest" not in head:
            continue
        index = head.index("pytest")
        if tokens[:1] and tokens[0].lower() in {"grep", "rg", "echo", "cat", "ls", "git"}:
            continue
        targets: set[str] = set()
        options: set[str] = set()
        rest = tokens[index + 1 :]
        skip = False
        for position, token in enumerate(rest):
            if skip:
                skip = False
                continue
            name = token.split("=", 1)[0]
            if token.startswith("-"):
                if name in _SELECTION:
                    value = token.split("=", 1)[1] if "=" in token else ""
                    if name in _VALUE_OPTIONS and "=" not in token and position + 1 < len(rest):
                        value = rest[position + 1]
                    options.add(f"{name}={value}")
                if name in _VALUE_OPTIONS and "=" not in token:
                    skip = True
                continue
            targets.add(token.replace("\\", "/").removeprefix("./").lower())
        found.append((frozenset(targets), frozenset(options)))
    return found


def covers(earlier: Run, later: Run) -> bool:
    """Whether ``earlier`` already ran everything ``later`` asks for (same options, no edit between)."""
    if earlier.options != later.options or earlier.epoch != later.epoch:
        return False
    if not earlier.targets:
        return True
    if not later.targets:
        return False

    def inside(target: str, container: str) -> bool:
        return (
            target == container or target.startswith(container.rstrip("/") + "/") or target.startswith(container + "::")
        )

    return all(any(inside(t, c) for c in earlier.targets) for t in later.targets)


def _is_operator_text(origin: object, content: object) -> bool:
    if isinstance(content, list):
        if any(not isinstance(b, dict) or b.get("type") != "text" for b in content):
            return False
        text = "".join(str(b.get("text", "")) for b in content)
    elif isinstance(content, str):
        text = content
    else:
        return False
    if isinstance(origin, dict):
        return origin.get("kind") == "human"
    stripped = text.lstrip()
    return bool(stripped) and not stripped.startswith(_INJECTED)


def _blocks(message: object) -> list[dict[str, Any]]:
    content = message.get("content") if isinstance(message, dict) else None
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _lines(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            found = _TYPE.match(line)
            if found and found.group(1) not in KEPT_TYPES:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("type") in KEPT_TYPES:
                yield event


def read_stream(path: Path, sidechain: bool, since: datetime | None, until: datetime | None) -> Stream:
    stream = Stream(path=path, sidechain=sidechain)
    for event in _lines(path):
        at = parse_time(event.get("timestamp"))
        if at is None or (since and at < since) or (until and at >= until):
            continue
        stream.times.append(at)
        kind = event.get("type")
        if kind == "pr-link":
            try:
                stream.pr_links.append((at, int(event.get("prNumber"))))
            except (TypeError, ValueError):
                pass
        elif kind == "system" and event.get("subtype") == "compact_boundary":
            stream.compactions.append(at)
        elif kind == "user" and not sidechain:
            if not event.get("isMeta") and not event.get("isSidechain"):
                message = event.get("message")
                if _is_operator_text(
                    event.get("origin"), message.get("content") if isinstance(message, dict) else None
                ):
                    stream.operator.append(at)
        elif kind == "assistant":
            _assistant(stream, event, at)
    return stream


def _assistant(stream: Stream, event: dict[str, Any], at: datetime) -> None:
    message = event.get("message")
    if not isinstance(message, dict):
        return
    ident = str(message.get("id") or event.get("requestId") or event.get("uuid"))
    usage = message.get("usage")
    if isinstance(usage, dict):
        numbers = {k: int(usage.get(k) or 0) for k in _USAGE_KEYS}
        old = stream.usage.get(ident)
        if old is None:
            stream.usage[ident] = (at, numbers)
        else:  # blocks of one response repeat the usage; the output count grows: keep the largest of each
            stream.usage[ident] = (old[0], {k: max(old[1][k], numbers[k]) for k in _USAGE_KEYS})
    for block in _blocks(message):
        block_type = block.get("type")
        if block_type == "text":
            text = str(block.get("text", ""))
            stream.markers.extend((at, name) for name, pattern in _MARKERS.items() if pattern.search(text))
        elif block_type == "tool_use":
            _tool(stream, block, at)


def _tool(stream: Stream, block: dict[str, Any], at: datetime) -> None:
    name = block.get("name")
    tool_input = block.get("input") if isinstance(block.get("input"), dict) else {}
    if name in EDIT_TOOLS:
        stream.edits += 1
        return
    if name not in SHELL_TOOLS:
        return
    command = str(tool_input.get("command", ""))
    if igx_wait_guard.wait_reason(command):
        stream.sleep_loops.append(at)
    if _TREE_CHANGE.search(command):
        stream.edits += 1
    for targets, options in pytest_targets(command):
        stream.pytest_runs.append(Run(at, targets, options, stream.edits))


def overlap(runs: list[Run]) -> int:
    """Number of runs covered by an earlier run of the same transcript (same options, no edit between)."""
    return sum(1 for i, run in enumerate(runs) if any(covers(earlier, run) for earlier in runs[:i]))


def _sum_usage(streams: Iterable[Stream], lo: datetime | None = None, hi: datetime | None = None) -> dict[str, int]:
    total = dict.fromkeys(_USAGE_KEYS, 0)
    for stream in streams:
        for at, numbers in stream.usage.values():
            if (lo and at < lo) or (hi and at > hi):
                continue
            for key in _USAGE_KEYS:
                total[key] += numbers[key]
    return total


def _turns(stream: Stream) -> int:
    return len(stream.usage)


def _span(times: list[datetime]) -> tuple[float, float]:
    if len(times) < 2:
        return 0.0, 0.0
    ordered = sorted(times)
    wall = (ordered[-1] - ordered[0]).total_seconds()
    active = sum(min(gap, ACTIVE_GAP_S) for gap in ((b - a).total_seconds() for a, b in zip(ordered, ordered[1:])))
    return round(wall, 1), round(active, 1)


def _tokens(numbers: dict[str, int]) -> dict[str, int]:
    return {
        "input": numbers["input_tokens"],
        "cache_creation": numbers["cache_creation_input_tokens"],
        "cache_read": numbers["cache_read_input_tokens"],
        "output": numbers["output_tokens"],
    }


def session_metrics(session: str, main: Stream | None, subs: list[Stream]) -> dict[str, Any]:
    streams = ([main] if main else []) + subs
    times = [t for s in streams for t in s.times]
    wall, active = _span(times)
    main_tokens = _sum_usage([main] if main else [])
    turns = _turns(main) if main else 0
    runs = [(s, len(s.pytest_runs), overlap(s.pytest_runs)) for s in streams]
    pytest_total = sum(r[1] for r in runs)
    pytest_overlap = sum(r[2] for r in runs)
    markers = [name for s in ([main] if main else []) for _, name in s.markers]
    return {
        "session": session,
        "first": min(times).isoformat() if times else None,
        "last": max(times).isoformat() if times else None,
        "wall_clock_s": wall,
        "active_s": active,
        "turns": turns,
        "subagent_turns": sum(_turns(s) for s in subs),
        "subagents": len(subs),
        "tokens_main": _tokens(main_tokens),
        "tokens_subagents": _tokens(_sum_usage(subs)),
        "cache_read_per_main_turn": round(main_tokens["cache_read_input_tokens"] / turns) if turns else 0,
        "compactions": len(main.compactions) if main else 0,
        "operator_messages": len(main.operator) if main else 0,
        "waiting": markers.count("waiting"),
        "escalation": markers.count("escalation"),
        "plan_complete": markers.count("plan_complete"),
        "sleep_loops": sum(len(s.sleep_loops) for s in streams),
        "pytest_invocations": pytest_total,
        "pytest_overlapping": pytest_overlap,
        "test_overlap_ratio": round(pytest_overlap / pytest_total, 4) if pytest_total else 0.0,
    }


def totals_of(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "wall_clock_s", "active_s", "turns", "subagent_turns", "subagents", "compactions", "operator_messages",
        "waiting", "escalation", "plan_complete", "sleep_loops", "pytest_invocations", "pytest_overlapping",
    )  # fmt: skip
    total: dict[str, Any] = {k: round(sum(r[k] for r in rows), 1) for k in keys}
    for group in ("tokens_main", "tokens_subagents"):
        total[group] = {k: sum(r[group][k] for r in rows) for k in rows[0][group]} if rows else {}
    turns = total["turns"]
    total["cache_read_per_main_turn"] = round(total["tokens_main"]["cache_read"] / turns) if turns else 0
    runs = total["pytest_invocations"]
    total["test_overlap_ratio"] = round(total["pytest_overlapping"] / runs, 4) if runs else 0.0
    total["sessions"] = len(rows)
    return total


def item_metrics(number: int, mains: dict[str, Stream], subs: dict[str, list[Stream]]) -> dict[str, Any]:
    """Tokens, wall-clock and Operator messages in the window that led to the PR link of ``number``."""
    best: dict[str, Any] = {"pr": number, "found": False}
    for session, stream in mains.items():
        links = sorted(stream.pr_links)
        for index, (at, linked) in enumerate(links):
            if linked != number:
                continue
            previous = [t for t, n in links[:index] if n != number]
            lo = max(previous) if previous else min(stream.times)
            streams = [stream, *subs.get(session, [])]
            numbers = _sum_usage(streams, lo, at)
            wall = (at - lo).total_seconds()
            active = _span([t for s in streams for t in s.times if lo <= t <= at])[1]
            interventions = sum(1 for t in stream.operator if lo <= t <= at)
            if not best["found"] or at > datetime.fromisoformat(best["linked_at"]):
                best = {
                    "pr": number,
                    "found": True,
                    "session": session,
                    "linked_at": at.isoformat(),
                    "tokens": _tokens(numbers),
                    "wall_clock_s": round(wall, 1),
                    "active_s": active,
                    "operator_interventions": interventions,
                }
    return best


def default_dir() -> Path:
    profile = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    project = os.environ.get("CLAUDE_PROJECT_DIR") or str(ROOT)
    return profile / "projects" / re.sub(r"[^A-Za-z0-9]", "-", project)


def collect(
    directory: Path, since: datetime | None, until: datetime | None
) -> tuple[dict[str, Stream], dict[str, list[Stream]]]:
    floor = since.timestamp() if since else None
    mains: dict[str, Stream] = {}
    subs: dict[str, list[Stream]] = {}
    for path in sorted(directory.glob("*.jsonl")):
        if floor is not None and path.stat().st_mtime < floor:
            continue
        stream = read_stream(path, False, since, until)
        if stream.times:
            mains[path.stem] = stream
    for path in sorted(directory.glob("*/subagents/*.jsonl")):
        session = path.parent.parent.name
        if floor is not None and path.stat().st_mtime < floor:
            continue
        stream = read_stream(path, True, since, until)
        if stream.times:
            subs.setdefault(session, []).append(stream)
    return mains, subs


def goal_prs(record: Path | None, prs: str | None) -> list[int]:
    numbers: list[int] = [int(p) for p in re.split(r"[,\s]+", prs or "") if p.strip()]
    if record is not None:
        data = json.loads(record.read_text(encoding="utf-8"))
        items = data.get("items", []) if isinstance(data, dict) else []
        numbers += [int(i["pr"]) for i in items if isinstance(i, dict) and i.get("pr")]
        numbers += [int(p) for p in (data.get("prs", []) if isinstance(data, dict) else [])]
    return sorted(set(numbers))


def build(directory: Path, since: datetime | None, until: datetime | None, prs: list[int]) -> dict[str, Any]:
    mains, subs = collect(directory, since, until)
    names = sorted(
        set(mains) | set(subs), key=lambda n: min(t for s in [mains.get(n), *subs.get(n, [])] if s for t in s.times)
    )
    rows = [session_metrics(name, mains.get(name), subs.get(name, [])) for name in names]
    items = [item_metrics(number, mains, subs) for number in prs]
    return {
        "directory": str(directory),
        "since": since.isoformat() if since else None,
        "until": (until - timedelta(seconds=1)).isoformat() if until else None,
        "totals": totals_of(rows),
        "sessions": rows,
        "items": items,
    }


def render(result: dict[str, Any]) -> str:
    out = [
        "session   turns  cr/turn  in  cache_read  out  compact  operator  wait  esc  done  "
        "sleep  pytest  overlap  wall_h"
    ]

    def line(label: str, row: dict[str, Any]) -> str:
        tokens = row["tokens_main"]
        return (
            f"{label:<9} {row['turns']:>5} {row['cache_read_per_main_turn']:>15} {tokens['input']:>7} "
            f"{tokens['cache_read']:>11} {tokens['output']:>7} {row['compactions']:>6} {row['operator_messages']:>8} "
            f"{row['waiting']:>4} {row['escalation']:>4} {row['plan_complete']:>4} {row['sleep_loops']:>5} "
            f"{row['pytest_invocations']:>6} {row['test_overlap_ratio']:>7.2f} {row['wall_clock_s'] / 3600:>7.2f}"
        )

    out += [line(row["session"][:8], row) for row in result["sessions"]]
    out.append(line("TOTAL", result["totals"]))
    for item in result["items"]:
        if item["found"]:
            tokens = item["tokens"]
            out.append(
                f"PR {item['pr']}: in {tokens['input']} cache_read {tokens['cache_read']} out {tokens['output']} "
                f"wall {item['wall_clock_s']} s active {item['active_s']} s operator {item['operator_interventions']}"
            )
        else:
            out.append(f"PR {item['pr']}: no PR link in the window")
    return "\n".join(out) + "\n"


def _date(value: str | None, end: bool) -> datetime | None:
    if not value:
        return None
    day = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    return day + timedelta(days=1) if end else day


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=None)
    parser.add_argument("--since")
    parser.add_argument("--until")
    parser.add_argument("--prs")
    parser.add_argument("--goal-record", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    result = build(
        args.dir or default_dir(),
        _date(args.since, False),
        _date(args.until, True),
        goal_prs(args.goal_record, args.prs),
    )
    text = render(result)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "metrics.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        (args.out / "metrics.txt").write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(json.dumps(result, indent=1) + "\n")
    sys.stderr.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
