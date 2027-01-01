# © Artur Czarnecki. All rights reserved.

"""IIS-W3-05: a goal submitted to the shipped strict GCA host is enriched once and may be replanned."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import pytest
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType, PlanDelta
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.goal_consumption import GoalConsumptionResult
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.execution.reasoning_tool_planning_composition import accepted_plan_ref
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.planning.task_planner import PlanStep
from intergrax.runtime.task.task import Task
from tests.qualification.prod_q import _prod_q_strict_http_invocation_identity_support as support
from tests.unit.applications.governed_contractor.test_iis_hw_a_gca_goal_host import (
    _ENABLED,
    _close_strict_sessions,
    _goal,
    _payload,
    _request,
    _serving_workspace,
    _strict_host,
)

from external_contractor_adapter.external_contractor_adapter_agent import ExternalContractorAdapterAgent
from governed_contractor_application.host import factory as gca_factory

pytestmark = pytest.mark.unit

__all__ = ["_close_strict_sessions"]

_AGENT_ID = "external_contractor_adapter"
_CAPABILITY = "external_contractor.adapt"
_ADDED = "follow-up"
_CRITERION = "work-adapted"


@dataclass
class _Observed:
    tenant_id: str = ""
    nodes: list[str] = field(default_factory=list)
    enriched_goals: list[Task] = field(default_factory=list)
    step_errors: list[str] = field(default_factory=list)
    result: GoalConsumptionResult | None = None


def _run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, replan: bool) -> _Observed:
    observed = _Observed()
    monkeypatch.setenv(_ENABLED, "true")

    build_profile = support._strict_http_environment_profile

    def _profile(*args: object, **kwargs: object) -> object:
        profile = build_profile(*args, **kwargs)
        orchestration = profile.orchestration_profile.model_copy(update={"allow_dynamic_replan": replan})
        return profile.model_copy(update={"orchestration_profile": orchestration})

    monkeypatch.setattr(support, "_strict_http_environment_profile", _profile)

    build_enricher = gca_factory.build_reliability_task_enricher

    def _counting_enricher(env: ApplicationEnvironmentProfile) -> Callable[[Task], Task]:
        enrich = build_enricher(env)

        def _enrich(task: Task) -> Task:
            if task.accepted_goal_ref is not None:
                observed.enriched_goals.append(task)
            return enrich(task)

        return _enrich

    monkeypatch.setattr(gca_factory, "build_reliability_task_enricher", _counting_enricher)

    def _decide(
        self: ExternalContractorAdapterAgent,
        step: AgentStep,
        output: StepOutput | None,
        ctx: RuntimeExecutionContext,
    ) -> AgentDecision:
        assert ctx.request is not None
        metadata = ctx.request.metadata
        node_id = str(metadata["graph_node_id"])
        observed.nodes.append(node_id)
        if len(observed.nodes) > 1:
            return AgentDecision(type=AgentDecisionType.COMPLETE, reason="done")
        accepted = accepted_plan_ref(metadata)
        added = PlanStep(
            step_id=_ADDED,
            agent_id=_AGENT_ID,
            capability=_CAPABILITY,
            depends_on=[node_id],
            covers_criteria=[_CRITERION],
        )
        return AgentDecision(
            type=AgentDecisionType.MODIFY_PLAN,
            reason="one more step is needed",
            suggested_plan_delta=PlanDelta(
                description="add a follow-up",
                add_nodes=[added.model_dump(mode="json")],
                parent_plan_id=accepted.plan_id if accepted else str(metadata["plan_id"]),
                parent_revision=accepted.revision if accepted else 0,
            ),
        )

    monkeypatch.setattr(ExternalContractorAdapterAgent, "decide_after_step", _decide)

    # Patched before the host is built: the loop keeps the bound method it was composed with.
    with patch.object(NexusLoop, "_finish_task", autospec=True, side_effect=NexusLoop._finish_task) as finished:
        fx = _strict_host(monkeypatch, tmp_path, revision_id=f"rev-w3-05-goal-replan-{replan}".lower())
        goal = _goal(fx.tenant_id)
        payload = _payload(goal, workspace_id=_serving_workspace(fx))
        with support.strict_http_qualification_asgi_lifespan(fx):
            observed.result = asyncio.run(fx.app.state.submit_goal(_request(fx.tenant_id), payload))
    # Read before post-run governance, which replaces the run's own errors.
    observed.step_errors = [error for item in finished.call_args.kwargs["executions"] for error in item.errors]
    observed.tenant_id = fx.tenant_id
    return observed


def _assert_enriched_once(observed: _Observed) -> None:
    (task,) = observed.enriched_goals
    assert observed.result is not None
    assert (task.tenant_id, task.accepted_goal_ref) == (observed.tenant_id, observed.result.goal_ref)


def test_gca_goal_run_executes_the_revised_plan(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    observed = _run(monkeypatch, tmp_path, replan=True)

    assert observed.nodes[1:] == [_ADDED], observed.result
    _assert_enriched_once(observed)


def test_gca_goal_run_refuses_a_revision_without_dynamic_replan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observed = _run(monkeypatch, tmp_path, replan=False)

    assert _ADDED not in observed.nodes, observed.result
    assert len(observed.nodes) == 1
    assert "MODIFY_PLAN_NOT_SUPPORTED" in observed.step_errors
    _assert_enriched_once(observed)
