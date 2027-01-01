# © Artur Czarnecki. All rights reserved.

"""Occurrences come from the platform ``RecurrenceRule``; no second schedule arithmetic."""

from __future__ import annotations

from intergrax.runtime.long_running.recurrence import RecurrenceRule

from .contracts import ScheduleSpec
from .errors import DeploymentRefused


def recurrence_rule(spec: ScheduleSpec, *, tenant_id: str, deployment_id: str) -> RecurrenceRule:
    try:
        return RecurrenceRule(
            rule_id=spec.rule_id,
            tenant_id=tenant_id,
            task_id=deployment_id,
            # The platform rule addresses a paused task; only its occurrence instants are used here.
            resume_token=deployment_id,
            interval_seconds=spec.interval_seconds,
            cron=spec.cron,
            timezone=spec.timezone,
            start_utc=spec.start_at,
        )
    except ValueError as exc:
        raise DeploymentRefused("sfx.deployment.schedule_invalid", f"start/schedule: {exc}; correct the rule") from exc
