# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08: asking a human, answering and resuming never give back consumed budget."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.execution_identity import mint_run_id
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.execution.active_execution_budget import peek_active_execution_budget
from intergrax.runtime.execution.budget.ledger import ExecutionBudgetLedger
from intergrax.runtime.execution.budget.models import BudgetUsageTotals
from intergrax.runtime.execution.budget.run_budget_ledger_selection import (
    ENV_RUN_BUDGET_LEDGER_DB,
    compose_configured_run_budget_ledger_factory,
)
from intergrax.runtime.execution.harness_task_execution_port import (
    build_harness_root_task_execution_port,
)
from intergrax.runtime.human.models import HumanResponseVerdict
from intergrax.runtime.long_running.notification import LoggingNotificationAdapter
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskState
from intergrax.runtime.task.task_contract import (
    TaskExecutionOptions,
    TaskHumanInput,
    TaskLongRunningOptions,
)
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner
from testing_support.admitted_root_governance_identity import (
    lab_admitted_root_governance_identity_for_task,
)
from testing_support.nexus_hitl_test_agent import (
    NexusBasicHitlTestAgent,
    prepare_nexus_hitl_resume_task,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_LIMIT = RunBudget(max_tool_calls=10)


class _SpendingHitlAgent(NexusBasicHitlTestAgent):
    """Spends two tool calls of the run budget before it asks the human."""

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        state = peek_active_execution_budget()
        assert state is not None
        state.ledger.consume_budget(state.execution_id, BudgetUsageTotals(tool_calls=2))
        return await super().run_step(step, ctx)


@pytest.mark.asyncio
async def test_answer_and_resume_keep_the_consumed_budget(tmp_path: Path) -> None:
    factory = compose_configured_run_budget_ledger_factory(
        _LIMIT, environ={ENV_RUN_BUDGET_LEDGER_DB: str(tmp_path / "budget.db")}
    )
    assert factory is not None
    NexusBasicHitlTestAgent.step_run_count = 0
    registry = AgentRegistry()
    registry.register(_SpendingHitlAgent(track_step_runs=True, extended_human_approval=True))
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.db")
    loop = NexusLoop(
        registry,
        checkpoint_store=store,
        notification_adapter=LoggingNotificationAdapter(),
        production_mode=False,
        run_budget=_LIMIT,
        execution_budget_ledger_factory=factory,
    )
    runner = UnifiedTaskRunner(
        build_harness_root_task_execution_port(loop),
        admitted_governance_identity_for_task=lab_admitted_root_governance_identity_for_task,
    )
    run_id = mint_run_id()
    context = TaskContext(capability="hitl.basic")

    paused = await runner.run_task(
        Task(
            tenant_id="t1",
            user_id="u1",
            message="approve",
            context=context,
            options=TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True)),
        ),
        run_id=run_id,
    )
    assert paused.state is TaskState.WAITING_FOR_HUMAN
    checkpoint = store.get_latest(paused.task_id, "t1")
    assert checkpoint is not None and checkpoint.runtime is not None

    def reopen() -> ExecutionBudgetLedger:
        return factory.create_ledger(tenant_id="t1", run_id=run_id, attempt_id=checkpoint.runtime.attempt_id)

    assert reopen().snapshot_root_available().max_tool_calls == 8

    resume = Task(
        tenant_id="t1",
        user_id="u1",
        message="approve",
        context=context,
        task_id=paused.task_id,
        options=TaskExecutionOptions(
            long_running=TaskLongRunningOptions(enabled=True, resume_token=paused.summary.resume_token),
            human=TaskHumanInput(response_text="approve", verdict=HumanResponseVerdict.APPROVE),
        ),
        metadata={"human_approved": True, "resume_token": paused.summary.resume_token},
    )
    prepare_nexus_hitl_resume_task(resume, loaded=checkpoint, run_id=run_id, human_approved=True)
    completed = await runner.run_task(
        resume,
        run_id=run_id,
        attempt_id=checkpoint.runtime.attempt_id,
        resume_checkpoint=checkpoint,
    )

    assert completed.state is TaskState.COMPLETED
    assert reopen().snapshot_root_available().max_tool_calls == 8
