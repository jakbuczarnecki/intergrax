# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from intergrax.runtime.nexus.budget.budget_diagnostics import BudgetExceededDiagV1
from intergrax.runtime.nexus.budget.budget_models import BudgetEnforcementMode, BudgetPolicy, RunBudget
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from intergrax.runtime.nexus.tracing.trace_models import TraceComponent, TraceLevel


class BudgetExceededError(RuntimeError):
    """
    Raised when a hard budget is exceeded and enforcement mode is ABORT.
    """


class BudgetEnforcer:
    def __init__(self, budget: RunBudget, policy: BudgetPolicy) -> None:
        self._budget = budget
        self._policy = policy

    def check_llm_calls(self, *, run_id: str, llm_calls: int, state: RuntimeState) -> None:
        limit = self._budget.max_llm_calls
        if limit is None:
            return
        if llm_calls <= limit:
            return

        state.trace_event(
            component=TraceComponent.POLICY,
            step="budget_exceeded",
            level=TraceLevel.ERROR,
            message="Budget exceeded: max_llm_calls",
            payload=BudgetExceededDiagV1(
                run_id=run_id,
                budget_name="max_llm_calls",
                limit=limit,
                actual=llm_calls,
                enforcement_mode=self._policy.enforcement_mode.value,
            ),
        )

        if self._policy.enforcement_mode is BudgetEnforcementMode.ABORT:
            raise BudgetExceededError(f"Budget exceeded: max_llm_calls ({llm_calls} > {limit})")

    def check_tool_calls(self, *, run_id: str, tool_calls: int, state: RuntimeState) -> None:
        limit = self._budget.max_tool_calls
        if limit is None:
            return
        if tool_calls <= limit:
            return

        state.trace_event(
            component=TraceComponent.POLICY,
            step="budget_exceeded",
            level=TraceLevel.ERROR,
            message="Budget exceeded: max_tool_calls",
            payload=BudgetExceededDiagV1(
                run_id=run_id,
                budget_name="max_tool_calls",
                limit=limit,
                actual=tool_calls,
                enforcement_mode=self._policy.enforcement_mode.value,
            ),
        )

        if self._policy.enforcement_mode is BudgetEnforcementMode.ABORT:
            raise BudgetExceededError(f"Budget exceeded: max_tool_calls ({tool_calls} > {limit})")

    def check_planner_iterations(
        self,
        *,
        run_id: str,
        planner_iterations: int,
        state: RuntimeState,
    ) -> None:
        limit = self._budget.max_planner_iterations
        if limit is None:
            return
        if planner_iterations <= limit:
            return

        state.trace_event(
            component=TraceComponent.POLICY,
            step="budget_exceeded",
            level=TraceLevel.ERROR,
            message="Budget exceeded: max_planner_iterations",
            payload=BudgetExceededDiagV1(
                run_id=run_id,
                budget_name="max_planner_iterations",
                limit=limit,
                actual=planner_iterations,
                enforcement_mode=self._policy.enforcement_mode.value,
            ),
        )

        if self._policy.enforcement_mode is BudgetEnforcementMode.ABORT:
            raise BudgetExceededError(f"Budget exceeded: max_planner_iterations ({planner_iterations} > {limit})")

    def check_rag_invocations(
        self,
        *,
        run_id: str,
        rag_invocations: int,
        state: RuntimeState,
    ) -> None:
        limit = self._budget.max_rag_invocations
        if limit is None:
            return
        if rag_invocations <= limit:
            return

        state.trace_event(
            component=TraceComponent.POLICY,
            step="budget_exceeded",
            level=TraceLevel.ERROR,
            message="Budget exceeded: max_rag_invocations",
            payload=BudgetExceededDiagV1(
                run_id=run_id,
                budget_name="max_rag_invocations",
                limit=limit,
                actual=rag_invocations,
                enforcement_mode=self._policy.enforcement_mode.value,
            ),
        )

        if self._policy.enforcement_mode is BudgetEnforcementMode.ABORT:
            raise BudgetExceededError(f"Budget exceeded: max_rag_invocations ({rag_invocations} > {limit})")

    def check_websearch_invocations(
        self,
        *,
        run_id: str,
        websearch_invocations: int,
        state: RuntimeState,
    ) -> None:
        limit = self._budget.max_websearch_invocations
        if limit is None:
            return
        if websearch_invocations <= limit:
            return

        state.trace_event(
            component=TraceComponent.POLICY,
            step="budget_exceeded",
            level=TraceLevel.ERROR,
            message="Budget exceeded: max_websearch_invocations",
            payload=BudgetExceededDiagV1(
                run_id=run_id,
                budget_name="max_websearch_invocations",
                limit=limit,
                actual=websearch_invocations,
                enforcement_mode=self._policy.enforcement_mode.value,
            ),
        )

        if self._policy.enforcement_mode is BudgetEnforcementMode.ABORT:
            raise BudgetExceededError(f"Budget exceeded: max_websearch_invocations ({websearch_invocations} > {limit})")

    def check_total_tokens(self, *, run_id: str, total_tokens: int, state: RuntimeState) -> None:
        limit = self._budget.max_total_tokens
        if limit is None:
            return
        if total_tokens <= limit:
            return

        state.trace_event(
            component=TraceComponent.POLICY,
            step="budget_exceeded",
            level=TraceLevel.ERROR,
            message="Budget exceeded: max_total_tokens",
            payload=BudgetExceededDiagV1(
                run_id=run_id,
                budget_name="max_total_tokens",
                limit=limit,
                actual=total_tokens,
                enforcement_mode=self._policy.enforcement_mode.value,
            ),
        )

        if self._policy.enforcement_mode is BudgetEnforcementMode.ABORT:
            raise BudgetExceededError(f"Budget exceeded: max_total_tokens ({total_tokens} > {limit})")

    def check_call_worst_case(
        self,
        *,
        run_id: str,
        consumed_tokens: int,
        worst_case_tokens: int,
        state: RuntimeState | None = None,
    ) -> None:
        """Pre-call bound: refuse a model call whose worst case would cross the token grant.

        ``consumed_tokens`` is what the canonical ledger already charged; ``worst_case_tokens`` is
        the declared per-call ceiling. A call is admitted only when both fit in ``max_total_tokens``.
        Same enforcement-mode semantics as ``check_total_tokens``: ABORT raises, HITL only traces.
        """
        limit = self._budget.max_total_tokens
        if limit is None:
            return
        projected = consumed_tokens + worst_case_tokens
        if projected <= limit:
            return

        if state is not None:
            state.trace_event(
                component=TraceComponent.POLICY,
                step="budget_exceeded",
                level=TraceLevel.ERROR,
                message="Budget exceeded: max_total_tokens (pre-call worst case)",
                payload=BudgetExceededDiagV1(
                    run_id=run_id,
                    budget_name="max_total_tokens",
                    limit=limit,
                    actual=projected,
                    enforcement_mode=self._policy.enforcement_mode.value,
                ),
            )

        if self._policy.enforcement_mode is BudgetEnforcementMode.ABORT:
            raise BudgetExceededError(f"Budget exceeded: pre-call max_total_tokens ({projected} > {limit})")

    def check_wall_time(self, *, run_id: str, elapsed_seconds: float, state: RuntimeState) -> None:
        """Emit trace and abort after canonical wall-time authority reports exhaustion.

        Compatibility adapter only: does **not** compare ``elapsed_seconds`` to
        ``max_wall_time_seconds``. ``elapsed_seconds`` is observability input
        (for example ``RuntimeState.started_at_utc`` delta) and must not drive
        the expiry decision.
        """
        limit = self._budget.max_wall_time_seconds
        reported_limit = limit if limit is not None else max(elapsed_seconds, 0.0)
        reported_actual = max(elapsed_seconds, reported_limit + 0.001)

        state.trace_event(
            component=TraceComponent.POLICY,
            step="budget_exceeded",
            level=TraceLevel.ERROR,
            message="Budget exceeded: max_wall_time_seconds",
            payload=BudgetExceededDiagV1(
                run_id=run_id,
                budget_name="max_wall_time_seconds",
                limit=reported_limit,
                actual=reported_actual,
                enforcement_mode=self._policy.enforcement_mode.value,
            ),
        )

        if self._policy.enforcement_mode is BudgetEnforcementMode.ABORT:
            raise BudgetExceededError(
                f"Budget exceeded: max_wall_time_seconds ({reported_actual:.3f} > {reported_limit})"
            )

    def check_replans(self, *, run_id: str, replans: int, state: RuntimeState) -> None:
        limit = self._budget.max_replans
        if limit is None:
            return
        if replans <= limit:
            return

        state.trace_event(
            component=TraceComponent.POLICY,
            step="budget_exceeded",
            level=TraceLevel.ERROR,
            message="Budget exceeded: max_replans",
            payload=BudgetExceededDiagV1(
                run_id=run_id,
                budget_name="max_replans",
                limit=limit,
                actual=replans,
                enforcement_mode=self._policy.enforcement_mode.value,
            ),
        )

        if self._policy.enforcement_mode is BudgetEnforcementMode.ABORT:
            raise BudgetExceededError(f"Budget exceeded: max_replans ({replans} > {limit})")
