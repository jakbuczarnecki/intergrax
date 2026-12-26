# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.autonomous_work.obstacle_recovery import RecoveryStrategy
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.execution_retry import ExecutionRetryEligibilityRequest
from intergrax.contracts.resilience_policy import FailureClass, FailureResponse, ResiliencePolicy
from intergrax.contracts.tier2_agent import Tier2Agent
from intergrax.contracts.validation import ValidationResult
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.execution.retry.service import classify_retry_failure, select_execution_recovery
from intergrax.runtime.hooks.governance_hooks import hook_context_for_task, run_hook_pair
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.interrupts.handler import is_safe_stop, recorded_stop_reason
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline
from intergrax.runtime.nexus.retry.retry_types import RetryDecision, RetryRecord
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.resilience.policy_resolver import resolve_failure_action
from intergrax.runtime.task.task import Task

ExecuteFn = Callable[[Tier2Agent], Awaitable[AgentExecutionResult]]
RetryNotifyFn = Callable[[RetryRecord], None] | Callable[[RetryRecord], Awaitable[None]]
EffectUnsettledFn = Callable[[AgentExecutionResult], bool]


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 1
    retry_alternate_agent: bool = True


class RetryEngine:
    """Bounded local retry of the same agent (§31, Phase B.5).

    Another agent is never chosen here: ``GraphExecutor`` owns the exchange of a role.
    """

    def __init__(
        self,
        registry: AgentRegistryRead,
        *,
        policy: RetryPolicy | None = None,
        middleware: MiddlewarePipeline | None = None,
        production_mode: bool = False,
    ) -> None:
        self._registry = registry
        self._production_mode = production_mode
        self._policy = policy or RetryPolicy()
        self._middleware = middleware

    @property
    def production_mode(self) -> bool:
        return self._production_mode

    @property
    def allows_exchange(self) -> bool:
        """Without a retry budget the role is not handed to another agent either."""
        return self._policy.max_retries > 0

    def decide(
        self,
        task: Task,
        *,
        agent_id: str,
        validation: ValidationResult,
        attempt: int,
        identical_failure: bool = False,
        effect_unsettled: bool = False,
    ) -> RetryDecision:
        """Whether ``agent_id`` may run the same step again."""
        if validation.valid:
            return RetryDecision(should_retry=False)
        if attempt >= self._policy.max_retries:
            return RetryDecision(should_retry=False, reason="max_retries_exceeded")

        if not self._policy.retry_alternate_agent:
            return RetryDecision(should_retry=False, reason="retry_disabled")

        reason = "validation_failed"
        resilience_policy = _resilience_policy_from_task(task)
        if resilience_policy is not None:
            resolution = resolve_failure_action(
                FailureClass.QUALITY_ERROR,
                policy=resilience_policy,
                attempt=attempt,
            )
            # ``retry_alternate`` belongs to the graph; only a plain retry repeats the agent here.
            if resolution.response is not FailureResponse.RETRY:
                return RetryDecision(should_retry=False, reason=resolution.reason)
            reason = resolution.reason

        selection = select_execution_recovery(
            ExecutionRetryEligibilityRequest(
                classification=classify_retry_failure(
                    reason="local_retry",
                    failure_class=FailureClass.QUALITY_ERROR,
                    has_unknown_side_effect=effect_unsettled,
                ),
                attempt_number=min(attempt + 1, 64),
                max_attempts=min(self._policy.max_retries + 1, 64),
                cancelled=CancellationCoordinator.is_requested(task.metadata),
            ),
            identical_failure=identical_failure,
        )
        if selection.chosen is not RecoveryStrategy.RETRY:
            return RetryDecision(should_retry=False, reason=selection.refused[0][1])
        return RetryDecision(should_retry=True, reason=reason)

    async def execute_with_retry(
        self,
        task: Task,
        initial_agent: Tier2Agent,
        execute_fn: ExecuteFn,
        *,
        validate_fn: Callable[[AgentExecutionResult, Tier2Agent], ValidationResult],
        on_retry: RetryNotifyFn | None = None,
        effect_unsettled: EffectUnsettledFn | None = None,
    ) -> tuple[AgentExecutionResult, list[RetryRecord], ValidationResult]:
        agent = initial_agent
        records: list[RetryRecord] = []
        attempt = 0
        validation = ValidationResult(valid=False, errors=["not executed"])
        previous_failure: tuple[object, ...] | None = None

        while True:
            execution = await execute_fn(agent)
            if execution.status == AgentExecutionStatus.NEEDS_INPUT:
                return (
                    execution,
                    records,
                    ValidationResult(valid=False, errors=["awaiting_human_input"]),
                )
            validation = validate_fn(execution, agent)
            if validation.valid or is_safe_stop(recorded_stop_reason(execution)):
                return execution, records, validation

            failure = (execution.summary, tuple(execution.errors), tuple(validation.errors))
            decision = self.decide(
                task,
                agent_id=agent.get_contract().id,
                validation=validation,
                attempt=attempt,
                identical_failure=failure == previous_failure,
                effect_unsettled=effect_unsettled is not None and effect_unsettled(execution),
            )
            previous_failure = failure
            if not decision.should_retry:
                return execution, records, validation

            ctx = hook_context_for_task(
                task_id=task.task_id,
                run_id=task.task_id,
                agent_id=agent.get_contract().id,
                phase=ExecutionPhase.RETRY_HANDLING,
                runtime_state={"reason": decision.reason, "attempt": attempt + 1},
            )
            await run_hook_pair(
                self._middleware,
                HookPoint.BEFORE_RETRY,
                HookPoint.AFTER_RETRY,
                ctx,
            )

            attempt += 1
            record = RetryRecord(
                attempt=attempt,
                agent_id=agent.get_contract().id,
                reason=decision.reason,
            )
            records.append(record)
            if on_retry is not None:
                await _notify_retry(on_retry, record)

    def _find_alternate_agent(
        self,
        task: Task,
        *,
        excluded: set[str],
    ) -> str | None:
        capability = task.context.capability
        if capability:
            for agent in self._registry.find_by_capability(
                capability,
                production_mode=self._production_mode,
            ):
                aid = agent.get_contract().id
                if aid not in excluded:
                    return aid

        candidate_ids = (
            self._registry.list_routable_agent_ids(production_mode=True)
            if self._production_mode
            else self._registry.list_agent_ids()
        )
        for aid in candidate_ids:
            if aid not in excluded:
                return aid
        return None


async def _notify_retry(on_retry: RetryNotifyFn, record: RetryRecord) -> None:
    result = on_retry(record)
    if isinstance(result, Awaitable):
        await result


def _resilience_policy_from_task(task: Task) -> ResiliencePolicy | None:
    raw = task.metadata.get("resilience_policy.v1")
    if isinstance(raw, dict):
        return ResiliencePolicy.model_validate(raw)
    return None
