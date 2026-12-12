# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Shared pieces of the durable ``UncertainScheduleSource`` implementations (SQLite, PostgreSQL)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

from intergrax.runtime.long_running.scheduled_resume import ScheduledResume, ScheduledResumeStatus
from intergrax.runtime.long_running.scheduled_resume_metadata import ScheduledResumeMetadataValidationError
from intergrax.runtime.long_running.uncertain_reconciler import StartedMarker, UncertainOutcome

__all__ = ["collect_uncertain_entries", "started_marker_from_row", "uncertain_target_status"]

logger = logging.getLogger(__name__)


def uncertain_target_status(outcome: UncertainOutcome) -> ScheduledResumeStatus:
    """Status an UNCERTAIN row moves to; ``UNPROVEN`` (and anything unknown) is refused."""
    if outcome is UncertainOutcome.EXECUTION_PROVEN:
        return ScheduledResumeStatus.COMPLETED
    if outcome is UncertainOutcome.NOT_STARTED_PROVEN:
        return ScheduledResumeStatus.PENDING
    raise ValueError(f"UNCERTAIN schedule cannot be resolved with outcome {outcome!r}")


def collect_uncertain_entries(
    fetch_page: Callable[[int, int], Sequence[Any]],
    parse: Callable[[Any], ScheduledResume],
    limit: int,
) -> list[ScheduledResume]:
    """Up to ``limit`` parsable rows from ``fetch_page(offset, page_size)``.

    A malformed quarantined row stays UNCERTAIN for an operator; it is skipped (and logged) and
    never starves the rows behind it.
    """
    entries: list[ScheduledResume] = []
    offset = 0
    page_size = max(limit, 1)
    while len(entries) < limit:
        rows = fetch_page(offset, page_size)
        if not rows:
            break
        offset += len(rows)
        for row in rows:
            try:
                entries.append(parse(row))
            except ScheduledResumeMetadataValidationError:
                logger.error("uncertain scheduled resume %s is malformed; left for an operator", row["schedule_id"])
            if len(entries) >= limit:
                break
        if len(rows) < page_size:
            break
    return entries


def started_marker_from_row(row: Any) -> StartedMarker | None:
    """Marker of a schedule row; ``None`` (unknown) for no row or a NULL ``started_count`` (pre-marker row)."""
    if row is None or row["started_count"] is None:
        return None
    started_fence = row["started_fence"]
    return StartedMarker(
        started_fence=None if started_fence is None else int(started_fence),
        started_count=int(row["started_count"]),
    )
