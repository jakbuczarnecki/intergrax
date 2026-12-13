# © Artur Czarnecki. All rights reserved.

"""ECS-X-PRODV-R1 (#1739) production delta disposition (Slack companion is an active-work source)."""

from __future__ import annotations

from typing import Final

# Squash-merge commit of #1739 on `development`; the evidence below is part of that commit. Path-exact; not an
# independent replay.
ECS_X_PRODV_R1_QUALIFICATION_HEAD: Final[str] = "204e16d624a5dfefa31dd89bfb6f75127f64ce0c"

_EV_ACTIVE_WORK: Final[str] = (
    "applications/local_workspace_application/tests/hosting/test_slack_companion_active_work.py"
)
_EV_OWNERSHIP: Final[str] = (
    "applications/local_workspace_application/tests/hosting/test_injected_sync_runtime_ownership.py"
)

ECS_X_PRODV_R1_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "applications/local_workspace_application/slack_companion/companion.py",
        "ECS-X-PRODV-R1 #1739 LKW-2: SlackCompanion counts a turn from acceptance to its end (released in "
        "finally), refuses a turn that starts after stop_intake, offers in_flight_count and wait_idle, and "
        "wire_slack_companion appends it to app.state.queue_active_work_sources so the hosted shutdown drain "
        "waits for it; with no companion the sources are unchanged; the rest of the diff is import order and "
        "line wrapping",
        _EV_ACTIVE_WORK,
    ),
    (
        _EV_ACTIVE_WORK,
        "ECS-X-PRODV-R1 #1739: new test file for the companion active-work source (test only, no product code)",
        _EV_ACTIVE_WORK,
    ),
    (
        _EV_OWNERSHIP,
        "ECS-X-PRODV-R1 #1739 LKW-1: new test file pinning that the mount neither starts, stops nor registers "
        "an injected runtime it does not own (test only, no product code)",
        _EV_OWNERSHIP,
    ),
)
