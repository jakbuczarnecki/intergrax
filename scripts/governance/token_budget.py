"""Read-only rolling token monitor across local Claude Code sessions.

Processed tokens, including cache reads, are not subscription-limit units.
The thresholds are operational pilot values, not Anthropic quota estimates.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from scripts.governance.token_usage import Request, iter_transcripts, parse_transcript, resolve_roots

DEFAULT_BURST = 40_000_000  # Intergrax 7-day sample: 15-min p50 9.6M, p90 110.7M
DEFAULT_HOUR = 120_000_000  # Intergrax 7-day sample: 60-min p50 25.4M, p90 285.1M
WARNING_FRACTION = 0.7


def _window(requests: list[Request]) -> dict[str, int | float]:
    return {
        "requests": len(requests),
        "processed_tokens": sum(r.processed for r in requests),
        "cache_read_tokens": sum(r.cache_read for r in requests),
        "output_tokens": sum(r.output for r in requests),
        "estimated_api_usd": round(sum(r.cost_usd() for r in requests), 4),
    }


def snapshot(
    projects: Path | Sequence[Path] | None,
    *,
    include: str = "intergrax",
    exclude: str = "",
    burst_limit: int = DEFAULT_BURST,
    hour_limit: int = DEFAULT_HOUR,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Aggregate the last 15 and 60 minutes; deduplicate copied message ids."""
    if burst_limit <= 0 or hour_limit <= 0:
        raise ValueError("budgets must be positive")
    now = now or datetime.now(UTC)
    start, burst_start = now - timedelta(hours=1), now - timedelta(minutes=15)
    records: dict[tuple[str, ...], Request] = {}
    main_sessions: set[tuple[str, str]] = set()
    sub_sessions: set[tuple[str, str]] = set()
    matched, failures = 0, 0
    by_root: dict[str, int] = {}
    paths = [projects] if isinstance(projects, Path) else projects
    for root_label, root_path in resolve_roots(paths):
        if not root_path.is_dir():
            continue
        by_root.setdefault(root_label, 0)
        try:
            for path, project, parent in iter_transcripts(root_path, include=include, exclude=exclude):
                matched += 1
                by_root[root_label] += 1
                try:
                    # Only for a live monitor: old, unchanged files cannot have live usage.
                    if path.stat().st_mtime < (start - timedelta(minutes=5)).timestamp():
                        continue
                    session = parse_transcript(path, project=project, parent_id=parent, start=start, end=now)
                    if session.requests:
                        target = sub_sessions if parent is not None else main_sessions
                        target.add((project, session.session_id))
                    for index, request in enumerate(session.requests):
                        key = (
                            ("message", request.message_id)
                            if request.message_id
                            else ("transcript", str(path), str(index))
                        )
                        previous = records.get(key)
                        if previous is None or request.processed > previous.processed:
                            records[key] = request
                except (OSError, ValueError, TypeError, AttributeError):
                    failures += 1
        except OSError:
            failures += 1
    requests = list(records.values())
    burst = [r for r in requests if datetime.fromisoformat(r.timestamp) >= burst_start]
    short, long = _window(burst), _window(requests)
    ratio = max(short["processed_tokens"] / burst_limit, long["processed_tokens"] / hour_limit)
    status = "partial" if failures else "ok" if matched else "unavailable"
    if ratio >= 1:
        level = "EXCEEDED"
    elif ratio >= WARNING_FRACTION:
        level = "WARNING"
    else:
        level = "NORMAL" if status == "ok" else "UNKNOWN"
    return {
        "schema": "igx_token_budget_v1",
        "as_of": now.isoformat(),
        "status": status,
        "level": level,
        "matched_transcripts": matched,
        "matched_by_root": dict(sorted(by_root.items())),
        "read_errors": failures,
        "recent_main_sessions": len(main_sessions),
        "recent_subagent_sessions": len(sub_sessions),
        "last_15m": short,
        "last_60m": long,
        "limits": {"last_15m": burst_limit, "last_60m": hour_limit},
        "warning_fraction": WARNING_FRACTION,
        "subscription_limit": "not_available",
        "enforcement": "advisory_only",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local Intergrax token monitor; no model calls.")
    parser.add_argument(
        "--projects-dir",
        type=Path,
        action="append",
        default=None,
        help="transcripts root; repeatable; replaces the defaults (~/.claude, CLAUDE_CONFIG_DIR, Desktop profiles)",
    )
    parser.add_argument("--include", default="intergrax")
    parser.add_argument("--exclude", default="")
    parser.add_argument("--burst", type=int, default=DEFAULT_BURST)
    parser.add_argument("--hour", type=int, default=DEFAULT_HOUR)
    parser.add_argument("--watch", type=int, default=0, metavar="SECONDS")
    parser.add_argument("--json", action="store_true", help="JSON (also the default)")
    args = parser.parse_args(argv)
    if args.burst <= 0 or args.hour <= 0 or args.watch < 0:
        parser.error("budgets must be positive; watch must be nonnegative")
    try:
        while True:
            result = snapshot(
                args.projects_dir,
                include=args.include,
                exclude=args.exclude,
                burst_limit=args.burst,
                hour_limit=args.hour,
            )
            print(json.dumps(result, indent=2), flush=True)
            if args.watch == 0:
                return 0
            time.sleep(max(15, args.watch))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
