# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""The patterns hand ``tool_choice`` to the planner; the shipped planner must take it and pass it on."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from intergrax.runtime.nexus.tools.catalog_tool_planner import CatalogToolPlanner
from intergrax.runtime.nexus.tools.patterns.single_pass import SinglePassPattern
from intergrax.runtime.nexus.tools.public_tool_invocation_pattern_bridge import _RuntimeToolInvocationPlannerPort
from intergrax.runtime.nexus.tools.tool_planning_service import ToolPlanningService
from intergrax.tools.core.tool_plan import ToolCallPlan
from intergrax.tools.core.tool_plan_decision import ToolPlanDecision

pytestmark = pytest.mark.unit


def _planner() -> tuple[CatalogToolPlanner, MagicMock]:
    service = MagicMock(spec=ToolPlanningService)
    service.tools = MagicMock()
    service.plan_tools.return_value = ToolPlanDecision(final_answer=None, tool_plan=ToolCallPlan(calls=[]), messages=[])
    return CatalogToolPlanner(_service=service), service


@pytest.mark.parametrize(("mode", "choice"), [("auto", "auto"), ("required", "required"), ("off", "none")])
def test_single_pass_plans_with_the_shipped_planner(mode: str, choice: str) -> None:
    planner, service = _planner()
    state = MagicMock(run_id="run-1")
    state.context = SimpleNamespace(config=SimpleNamespace(tools_mode=mode))

    result = SinglePassPattern().execute(
        state=state,
        invoker=MagicMock(),
        planner=planner,
        plan=None,
        allowed_tool_ids=None,
        max_iterations=1,
        planner_input="read the record",
    )

    assert result.stop_reason == "empty_tool_calls"
    assert service.plan_tools.call_args.kwargs["tool_choice"] == choice


def test_a_plugin_pattern_plans_with_the_shipped_planner() -> None:
    planner, service = _planner()

    _RuntimeToolInvocationPlannerPort(planner).plan_tools("read the record", run_id="run-1", tool_choice="required")

    assert service.plan_tools.call_args.kwargs["tool_choice"] == "required"
