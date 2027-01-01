# © Artur Czarnecki. All rights reserved.

"""The Intelligence candidate: the same task run through the goal path of the shared host (IIS-W9-02).

Path: ``build_harness_host_runtime`` with an accepted goal -> engine planner -> plan graph ->
UAEP agent step per node -> ``ToolRuntime`` gateway -> sandbox -> goal verification -> goal outcome.
The goal is built from the brief alone; the product's verdict is its own claim and the suite oracle
still grades the trial. The worker loop is the baseline loop, so only the orchestration differs.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

from benchmarks.intelligence_x.harness.agent import (
    INTERRUPTIONS,
    AttemptFailed,
    BaselineAgent,
)
from benchmarks.intelligence_x.harness.contract import build_agent_contract
from benchmarks.intelligence_x.harness.probe import Probe
from benchmarks.intelligence_x.harness.runtime import AdmittedRuntimeTrialRunner, HostBinding
from benchmarks.intelligence_x.sandbox import Sandbox, ToolFailure
from benchmarks.intelligence_x.schema import TaskBrief
from intergrax.applications._shared.application_decision_composition import GoalCriterionVerificationRecipe
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    AcceptedGoalId,
    GoalCriterionId,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.goal_consumption import GOAL_COMPLETION_KEY, GOAL_OUTCOME_KEY
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.runtime.decision_verification_stages import STRUCTURAL_VERIFICATION_STAGE_KIND
from intergrax.runtime.nexus.orchestration.goal_completion import GoalCompletionVerdict
from intergrax.runtime.task.task import Task, TaskResult
from intergrax.runtime.task.task_state import TaskState

GOAL_CRITERION = GoalCriterionId("objective-answered")
VERIFICATION_REF = "check:ixbench-structural"


@runtime_checkable
class _MessageCarrier(Protocol):
    @property
    def message(self) -> object: ...


class TargetAgent(BaselineAgent):
    """The baseline loop, fed with the step the product's plan gave this node."""

    def _opening(self, ctx: RuntimeExecutionContext) -> str:
        request = ctx.request
        message = request.message if isinstance(request, _MessageCarrier) else None
        if not isinstance(message, str) or not message.strip():
            self._probe.failure = "missing_step_message"
            raise AttemptFailed("missing_step_message")
        return f"{message}\n\nTask brief: {self._brief.model_dump_json()}"


class MeteredAdapter(BaseLLMAdapter):
    """The product's own model requests, under the trial's model faults and token accounting.

    Only plain messages are offered; any other capability stays unsupported, so no request
    can pass unmetered.
    """

    def __init__(self, inner: LLMAdapter, *, sandbox: Sandbox, probe: Probe, deadline: float, max_tokens: int) -> None:
        super().__init__()
        self.provider = inner.provider
        self.model = inner.model
        self._inner = inner
        self._sandbox = sandbox
        self._probe = probe
        self._deadline = deadline
        self._max_tokens = max_tokens

    @property
    def context_window_tokens(self) -> int:
        return self._inner.context_window_tokens

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        if time.monotonic() > self._deadline:
            raise AttemptFailed("wall_limit")
        if self._probe.model_tokens > self._max_tokens:
            raise AttemptFailed("token_limit")
        try:
            self._sandbox.model_gate()
        except ToolFailure as failure:
            self._probe.record("model_fault", reason=failure.code)
            if failure.code in INTERRUPTIONS:
                # The error ends the run; the mark makes the runner start the next attempt.
                self._probe.interrupted = failure.code
            raise
        try:
            response = self._inner.generate_messages(
                messages, temperature=temperature, max_tokens=max_tokens, run_id=run_id
            )
        except Exception:
            self._probe.tokens_complete = False
            raise
        usage = response.usage
        self._probe.add_usage(None if usage is None else usage.total_tokens, response.served_model)
        self._probe.record("product_model_reply", reply=response.content)
        return response


@dataclass(frozen=True, slots=True)
class _TrialGoal:
    goal: AcceptedGoal

    def load_current_accepted_goal(self, *, tenant_id: str, goal_id: AcceptedGoalId) -> AcceptedGoal | None:
        if tenant_id != self.goal.tenant_id or goal_id != self.goal.goal_id:
            return None
        return self.goal


def goal_from_brief(brief: TaskBrief) -> AcceptedGoal:
    """One mandatory criterion: the objective itself, checked for a conforming completed result.

    No deterministic oracle and no independent evaluator exist for a brief, so the product can
    prove only the structure of the result.
    """
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id=brief.tenant,
        revision=1,
        parent=None,
        objective=brief.objective.strip(),
        success_criteria=(
            GoalSuccessCriterion(
                criterion_id=GOAL_CRITERION,
                statement=brief.objective.strip(),
                mandatory=True,
                verification_stage_kind=STRUCTURAL_VERIFICATION_STAGE_KIND,
                verification_ref=VERIFICATION_REF,
                evidence_expectation="a completed, schema-conforming agent result",
            ),
        ),
        constraints=(),
        scope_refs=(),
        input_refs=(),
        budget_ref="budget:ixbench-task-limits",
        policy_refs=(),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id="ixbench",
        accepted_at=datetime.now(UTC),
    )


class TargetTrialRunner(AdmittedRuntimeTrialRunner):
    """Same sandbox, limits, attempts and usage rules as the baseline; only the host binding differs."""

    agent_type = TargetAgent

    def _bind(
        self, brief: TaskBrief, sandbox: Sandbox, probe: Probe, adapter: LLMAdapter, deadline: float
    ) -> HostBinding:
        goal = goal_from_brief(brief)
        return HostBinding(
            llm_adapter=MeteredAdapter(
                adapter,
                sandbox=sandbox,
                probe=probe,
                deadline=deadline,
                max_tokens=brief.limits.max_model_tokens,
            ),
            planner_kind="engine",
            goal_source=_TrialGoal(goal),
            goal_recipes=(
                GoalCriterionVerificationRecipe(verification_ref=VERIFICATION_REF, contract=build_agent_contract()),
            ),
            goal_task=Task(
                tenant_id=brief.tenant,
                user_id="ixbench",
                message=brief.model_dump_json(),
                metadata={"workspace_id": "ixbench"},
                accepted_goal_ref=goal.revision_ref,
            ),
        )

    def _final_state(self, result: TaskResult, probe: Probe) -> str:
        completion = result.metadata.get(GOAL_COMPLETION_KEY)
        verdict = completion.get("verdict") if isinstance(completion, dict) else None
        probe.record(
            "goal_outcome",
            reason=f"state={result.state.value} verdict={verdict} outcome={result.metadata.get(GOAL_OUTCOME_KEY)}",
        )
        if result.state is TaskState.COMPLETED and verdict != GoalCompletionVerdict.VERIFIED_COMPLETE.value:
            # Completed without a verified goal means the goal path was not taken.
            return TaskState.PARTIALLY_COMPLETED.value
        return result.state.value
