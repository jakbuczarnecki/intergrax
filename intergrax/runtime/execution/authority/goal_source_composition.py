# © Artur Czarnecki. All rights reserved.

"""Optional composition of the accepted-goal source into host task execution (IIS-W2-03)."""

from __future__ import annotations

from dataclasses import replace

from intergrax.runtime.execution.authority.goal_binding import AcceptedGoalSource
from intergrax.runtime.execution.host_task import HostTaskExecution


def with_accepted_goal_source(
    execution: HostTaskExecution,
    source: AcceptedGoalSource | None,
) -> HostTaskExecution:
    """Without a source the execution is unchanged and goal-bound tasks stay refused."""
    if source is None:
        return execution
    return replace(execution, _accepted_goal_source=source)
