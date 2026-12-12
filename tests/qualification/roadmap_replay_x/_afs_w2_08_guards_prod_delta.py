# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08 production delta disposition (planner events no longer import execution runtime_state)."""

from __future__ import annotations

from typing import Final

# Commit of the AFS-W2-08 branch that carries the product change and the green guard below.
# Path-exact; not an independent replay.
AFS_W2_08_GUARDS_QUALIFICATION_HEAD: Final[str] = "5501923fee404517eb945593b3b731be5fbd7cbc"

AFS_W2_08_GUARDS_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/runtime/events/planner_events.py",
        "AFS-W2-08 eec1: record_plan_failed takes tenant_id, run_id and request_metadata instead of the "
        "execution RuntimeState, so the events plane no longer imports execution control; the emitted "
        "PLAN_FAILED event is unchanged (the function has no in-tree caller)",
        "tests/unit/runtime/architecture/test_eec1_execution_engine_cross_plane_certification.py",
    ),
)
