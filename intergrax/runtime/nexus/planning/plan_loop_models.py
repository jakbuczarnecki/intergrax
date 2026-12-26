# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

# Plan repair channel between the planning phase and a planner. It travels in metadata so that
# ``NexusTaskPlannerProtocol.plan(task, registry)`` keeps its signature.
# ``task.metadata``: ``{"errors": [...], "use_fallback": bool}``, present only during a repair call.
PLAN_REPAIR_REQUEST_METADATA_KEY = "plan_repair_request"
# ``plan_metadata``: set by a planner that called a model, reads the request above and owns a fallback.
PLAN_REPAIR_SUPPORTED_METADATA_KEY = "plan_repair_supported"
# ``plan_metadata`` and ``task.metadata``: JSON list of attempts (attempt, outcome, errors).
PLAN_REPAIR_HISTORY_METADATA_KEY = "plan_repair_history"


# ``task.metadata``: the ``AcceptedGoal`` of the run, present only during a planner call.
PLAN_ACCEPTED_GOAL_METADATA_KEY = "plan_accepted_goal"


class OnMaxReplansPolicy(str, Enum):  # noqa: UP042
    RAISE = "raise"
    HITL = "hitl"


@dataclass(frozen=True)
class PlanLoopPolicy:
    max_replans: int = 1
    # If replanning produces the same engine plan repeatedly, fail fast / escalate.
    max_same_plan_repeats: int = 1
    # Non-progress thresholds (IIS-W3-06): repeats tolerated before an alternative or a stop.
    max_identical_tool_retries: int = 1
    max_revisions_without_progress: int = 2

    on_max_replans: OnMaxReplansPolicy = OnMaxReplansPolicy.RAISE

    # Builder for escalation HITL message
    hitl_escalation_message_builder: Callable[[str | None], str] = lambda reason: (
        "I need one clarification to continue."
        + (f" Replan reason: {reason}" if reason else "")
        + " Please clarify what you want me to do next."
    )
