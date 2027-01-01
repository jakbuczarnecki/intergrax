# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08: asking a human, answering and resuming never give back consumed budget."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.execution_identity import AttemptId, RunId, mint_attempt_id, mint_run_id
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.execution.active_execution_budget import peek_active_execution_budget
from intergrax.runtime.execution.budget.ledger import (
    ExecutionBudgetLedger,
    ExecutionBudgetLedgerFactory,
    RunBudgetExecutionBudgetLedgerFactory,
)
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


async def _pause_and_resume(
    tmp_path: Path,
    *,
    run_budget: RunBudget | None,
    factory: ExecutionBudgetLedgerFactory | None,
    run_id: RunId,
    paused_check: Callable[[AttemptId], None],
) -> AttemptId:
    """Pause for a human answer and resume it; returns the attempt of the run."""
    NexusBasicHitlTestAgent.step_run_count = 0
    registry = AgentRegistry()
    registry.register(_SpendingHitlAgent(track_step_runs=True, extended_human_approval=True))
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.db")
    loop = NexusLoop(
        registry,
        checkpoint_store=store,
        notification_adapter=LoggingNotificationAdapter(),
        production_mode=False,
        run_budget=run_budget,
        execution_budget_ledger_factory=factory,
    )
    runner = UnifiedTaskRunner(
        build_harness_root_task_execution_port(loop),
        admitted_governance_identity_for_task=lab_admitted_root_governance_identity_for_task,
    )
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

    paused_check(checkpoint.runtime.attempt_id)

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
    return checkpoint.runtime.attempt_id


@pytest.mark.asyncio
async def test_answer_and_resume_keep_the_consumed_budget(tmp_path: Path) -> None:
    factory = compose_configured_run_budget_ledger_factory(
        _LIMIT, environ={ENV_RUN_BUDGET_LEDGER_DB: str(tmp_path / "budget.db")}
    )
    assert factory is not None
    run_id = mint_run_id()

    def reopen(attempt_id: AttemptId) -> ExecutionBudgetLedger:
        return factory.create_ledger(tenant_id="t1", run_id=run_id, attempt_id=attempt_id)

    def paused(attempt_id: AttemptId) -> None:
        assert reopen(attempt_id).snapshot_root_available().max_tool_calls == 8

    attempt_id = await _pause_and_resume(
        tmp_path, run_budget=_LIMIT, factory=factory, run_id=run_id, paused_check=paused
    )

    assert reopen(attempt_id).snapshot_root_available().max_tool_calls == 8


@pytest.mark.asyncio
async def test_default_factory_keeps_the_consumed_budget_until_the_run_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the durable ledger the account lives as long as the process."""
    served: list[ExecutionBudgetLedger] = []
    factories: list[RunBudgetExecutionBudgetLedgerFactory] = []
    create = RunBudgetExecutionBudgetLedgerFactory.create_ledger

    def recording(
        self: RunBudgetExecutionBudgetLedgerFactory,
        run_budget: RunBudget | None = None,
        *,
        tenant_id: str | None = None,
        run_id: RunId | None = None,
        attempt_id: AttemptId | None = None,
    ) -> ExecutionBudgetLedger:
        ledger = create(self, run_budget, tenant_id=tenant_id, run_id=run_id, attempt_id=attempt_id)
        factories.append(self)
        served.append(ledger)
        return ledger

    monkeypatch.setattr(RunBudgetExecutionBudgetLedgerFactory, "create_ledger", recording)
    run_id = mint_run_id()

    attempt_id = await _pause_and_resume(
        tmp_path, run_budget=_LIMIT, factory=None, run_id=run_id, paused_check=lambda _: None
    )

    assert len(served) == 2
    assert served[1] is served[0]
    assert served[1].snapshot_root_available().max_tool_calls == 8
    # The run ended, so the account is released.
    released = create(factories[0], tenant_id="t1", run_id=run_id, attempt_id=attempt_id)
    assert released is not served[0]


@pytest.mark.asyncio
async def test_unlimited_run_resumes(tmp_path: Path) -> None:
    await _pause_and_resume(tmp_path, run_budget=None, factory=None, run_id=mint_run_id(), paused_check=lambda _: None)


def test_kept_account_serves_only_the_same_tenant_run_and_attempt() -> None:
    factory = RunBudgetExecutionBudgetLedgerFactory(default_run_budget=_LIMIT)
    run_id, attempt_id = mint_run_id(), mint_attempt_id()
    kept = factory.create_ledger(tenant_id="t1", run_id=run_id, attempt_id=attempt_id)
    factory.keep_paused_run(kept, tenant_id="t1", run_id=run_id, attempt_id=attempt_id)

    assert factory.create_ledger(tenant_id="t1", run_id=run_id, attempt_id=attempt_id) is kept
    for tenant_id, other_run, other_attempt in (
        ("t2", run_id, attempt_id),
        ("t1", mint_run_id(), attempt_id),
        ("t1", run_id, mint_attempt_id()),
    ):
        other = factory.create_ledger(tenant_id=tenant_id, run_id=other_run, attempt_id=other_attempt)
        assert other is not kept
