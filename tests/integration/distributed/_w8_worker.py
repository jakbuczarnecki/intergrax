# © Artur Czarnecki. All rights reserved.

"""Entry of every W8 child process: ``python -m tests.integration.distributed._w8_worker ROLE CONFIG``.

The PostgreSQL DSN arrives in the environment only. Product mechanisms are composed as they are;
the one exception is ``lease_seconds``, which shortens the worker's fixed row lease in the child.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

from intergrax.contracts.execution_capacity_admission import (
    ExecutionCapacityAdmissionRequest,
    ExecutionCapacityOverloadMode,
    ExecutionCapacityPolicy,
)
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id
from intergrax.contracts.lease_claim import LeaseOwnership, StaleClaimError
from intergrax.integrations.providers.document_store.postgresql.bundle import (
    create_postgresql_document_store,
)
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue, colocated_worker
from intergrax.queueing.providers.document_store.document_store_task_queue import (
    DOCUMENT_STORE_TASK_QUEUE_PROVIDER,
    TaskRowClaimContext,
)
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_declares_external_side_effects,
    mark_background_task_external_effects_via_runtime_tool_invoker,
    mark_background_task_without_external_side_effects,
)
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.execution.budget.ledger import ROOT_BUDGET_POOL_PARENT, ExecutionBudgetLedger
from intergrax.runtime.execution.budget.models import BudgetUsageTotals, ExecutionBudgetError
from intergrax.runtime.execution.budget.run_budget_ledger_selection import (
    compose_configured_run_budget_ledger_factory,
)
from intergrax.runtime.execution.local_execution_capacity_admission import LocalExecutionCapacityAdmission
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.observability.document_store_causal_evidence_persistence import (
    wire_causal_evidence_persistence,
)
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from tests.integration.distributed._w8_journal import Journal, wait_for
from tests.qualification.dist_scale_x._worker_dsn import require_worker_dsn
from tests.unit.runtime.long_running import test_iis_w8_03_process_loss as process_loss

PURE_TASK = "w8.pure"
EFFECT_TASK = "w8.effect"
BUDGET_TASK = "w8.budget"
TOKENS_PER_TASK = 7
RUN_LIMIT = RunBudget(max_total_tokens=50, max_llm_calls=100)


class WorkerConfig(BaseModel):
    schema_name: str
    journal: str
    ledger: str
    stop_file: str = ""
    start_file: str = ""
    """A standby worker imports and composes, then starts its consumer only once this file exists."""
    rendezvous_processes: int = 1
    lease_seconds: int = 0
    max_retries: int = 0
    hang_at: str = ""
    stall_after_claim_seconds: float = 0.0
    """``before_effect`` or ``after_effect``: the handler never returns; the parent kills the process."""
    run_id: str = ""
    attempt_id: str = ""
    tenant: str = ""
    other_tenant: str = ""
    foreign_task_ids: list[str] = []
    foreign_key: str = ""


class Payload(BaseModel):
    label: str
    run_id: str = ""
    attempt_id: str = ""


class _Out(BaseModel):
    label: str


def _open_ledger(tenant: str, run_id: str, attempt_id: str, limit: RunBudget | None) -> ExecutionBudgetLedger | None:
    factory = compose_configured_run_budget_ledger_factory(limit)
    if factory is None:
        return None
    return factory.create_ledger(tenant_id=tenant, run_id=run_id, attempt_id=attempt_id)


def _spend(ledger: ExecutionBudgetLedger) -> bool:
    participant = mint_execution_id()
    try:
        ledger.ensure_shared_participant(participant, parent_execution_id=ROOT_BUDGET_POOL_PARENT)
        ledger.consume_budget(participant, BudgetUsageTotals(total_tokens=TOKENS_PER_TASK))
    except ExecutionBudgetError:
        return False
    return True


def _registry(config: WorkerConfig, journal: Journal) -> TaskExecutionRegistry:
    admission = LocalExecutionCapacityAdmission(
        ExecutionCapacityPolicy(max_concurrent_root_executions=1, overload_mode=ExecutionCapacityOverloadMode.REJECT)
    )

    async def admitted_once(tenant: str) -> None:
        permit = await admission.acquire(
            ExecutionCapacityAdmissionRequest(
                tenant_id=tenant,
                task_id=None,
                run_id=mint_run_id(),
                attempt_id=mint_attempt_id(),
                execution_id=mint_execution_id(),
            )
        )
        try:
            journal.add("admitted", tenant=tenant)
            if config.rendezvous_processes > 1:
                wait_for(
                    lambda: len({event.pid for event in journal.events("start")}) >= config.rendezvous_processes,
                    "a task in flight in every worker process",
                )
        finally:
            await permit.release()

    def run(tenant: str, payload: bytes, *, effect: bool) -> ToolExecutionResult[BaseModel]:
        request = Payload.model_validate_json(payload)
        journal.add("start", tenant=tenant, label=request.label)
        asyncio.run(admitted_once(tenant))
        if config.hang_at == "before_effect":
            journal.add("hanging", tenant=tenant, label=request.label)
            wait_for(lambda: False, "the parent kills this process", seconds=120)
        if effect:
            journal.add("effect", tenant=tenant, label=request.label)
        if config.hang_at == "after_effect":
            journal.add("hanging", tenant=tenant, label=request.label)
            wait_for(lambda: False, "the parent kills this process", seconds=120)
        journal.add("end", tenant=tenant, label=request.label)
        return ToolExecutionResult.ok(_Out(label=request.label))

    @mark_background_task_without_external_side_effects
    def pure(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[BaseModel]:
        return run(tenant_id, payload, effect=False)

    # The sink is a local fake, so no provider call exists to route; registration requires the declaration.
    @mark_background_task_external_effects_via_runtime_tool_invoker
    @mark_background_task_declares_external_side_effects
    def effectful(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[BaseModel]:
        return run(tenant_id, payload, effect=True)

    @mark_background_task_without_external_side_effects
    def budgeted(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[BaseModel]:
        request = Payload.model_validate_json(payload)
        ledger = _open_ledger(tenant_id, request.run_id, request.attempt_id, RUN_LIMIT)
        if ledger is None:
            raise RuntimeError("this worker has no shared budget ledger")
        journal.add("spent" if _spend(ledger) else "refused", tenant=tenant_id, label=request.label)
        return run(tenant_id, payload, effect=False)

    registry = TaskExecutionRegistry()
    registry.register(PURE_TASK, pure)
    registry.register(EFFECT_TASK, effectful)
    registry.register(BUDGET_TASK, budgeted)
    return registry


class _StallingQueue(DocumentStoreTaskQueue):
    """Delays the first claimed row before its lease heartbeat starts, as a slow store would."""

    stall_seconds = 0.0
    journal: Journal | None = None

    def assert_authoritative_claimed_request(
        self,
        handle: TaskHandle,
        request: TaskRequest,
        *,
        presented_claim: LeaseOwnership | None = None,
    ) -> None:
        if self.journal is not None:
            journal, self.journal = self.journal, None
            time.sleep(self.stall_seconds)
            journal.add("stalled", label=handle.task_id)
        super().assert_authoritative_claimed_request(handle, request, presented_claim=presented_claim)


def _queue(config: WorkerConfig) -> _StallingQueue:
    store = create_postgresql_document_store(tenant_schema=config.schema_name, dsn=require_worker_dsn())
    return _StallingQueue(store, idempotency_store=SQLiteIdempotencyStore(config.ledger))


def worker(config: WorkerConfig, journal: Journal) -> None:
    """One co-located worker over the shared PostgreSQL queue until the stop file appears."""
    if config.lease_seconds:
        colocated_worker._CLAIM_LEASE_SECONDS = config.lease_seconds
    queue = _queue(config)
    if config.stall_after_claim_seconds:
        queue.stall_seconds, queue.journal = config.stall_after_claim_seconds, journal
    dependencies = wire_background_execution_admission_dependencies(document_store=queue.document_store)
    retry = RetryPolicy(
        max_retries=config.max_retries,
        initial_backoff_seconds=0.0,
        backoff_multiplier=1.0,
        max_backoff_seconds=None,
        jitter=False,
        retry_on_lock_conflict=True,
        retry_on_handler_exception=True,
    )
    consumer = colocated_worker.DocumentStoreTaskWorker(
        queue,
        _registry(config, journal),
        poll_interval_seconds=0.05,
        claim_limit=1,
        identity_persistence=dependencies.identity_persistence,
        attempt_lifecycle=dependencies.attempt_lifecycle,
        execution_terminal=dependencies.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=queue.document_store),
        retry_policy=retry,
    )
    if config.start_file:
        journal.add("standby")
        wait_for(lambda: Path(config.start_file).exists(), "start requested", seconds=600)
    consumer.start()
    journal.add("ready")
    wait_for(lambda: Path(config.stop_file).exists(), "stop requested", seconds=600)
    consumer.stop()


def spender(config: WorkerConfig, journal: Journal) -> None:
    """Spend one Run's budget until refused, with whatever ledger setting this process was given."""
    ledger = _open_ledger(config.tenant, config.run_id, config.attempt_id, RUN_LIMIT)
    if ledger is None:
        journal.add("no_ledger", tenant=config.tenant)
        return
    journal.add("ready")
    wait_for(
        lambda: len(journal.events("ready")) >= config.rendezvous_processes,
        "every spender has opened the ledger",
    )
    while _spend(ledger):
        journal.add("spent", tenant=config.tenant)


def lost_claims(config: WorkerConfig, journal: Journal) -> None:
    """The IIS-W8-03 lost-worker helpers in a process that then dies hard, with a real short lease."""
    process_loss._LEASE_SECONDS = config.lease_seconds
    claims = process_loss.claim_schedules_and_die(config.journal + ".schedules", owner_id="lost", mark_started=True)
    process_loss.claim_effect_and_die(config.ledger, owner_id="lost")
    journal.add("claimed", detail=str(len(claims)))
    sys.stdout.flush()
    os._exit(0)


def intruder(config: WorkerConfig, journal: Journal) -> None:
    """One tenant's process reaching for another tenant's tasks, ledger entry and budget."""
    queue = _queue(config)
    ledger = SQLiteIdempotencyStore(config.ledger)
    mine, theirs = config.tenant, config.other_tenant
    for task_id in config.foreign_task_ids:
        handle = TaskHandle(task_id=task_id, provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER, tenant_id=mine)
        journal.add("status", label=task_id, detail=str(queue.get_status_if_present(handle)))
        journal.add("result", label=task_id, detail=str(queue.get_result(handle)))
        journal.add("cancel", label=task_id, detail=str(queue.cancel(handle)))
        queue.mark_succeeded(handle, output=b"forged")
        queue.mark_failed(handle, error_message="forged")
        try:
            queue.renew_row_claim(handle, presented_claim=None, lease_seconds=60)
        except StaleClaimError:
            journal.add("renew_refused", label=task_id)
    journal.add("listed", detail=",".join(sorted(task.task_id for task in queue.list_tasks(mine))))
    journal.add("ledger_status", detail=str(ledger.get_status(mine, config.foreign_key)))
    claimed = queue.claim_pending(
        tenant_id=mine,
        limit=8,
        claim_context=TaskRowClaimContext(owner_id=f"intruder-{os.getpid()}", lease_seconds=60),
    )
    journal.add("claimed", detail=",".join(sorted(request.tenant_id for _, request in claimed)))
    own = _open_ledger(mine, config.run_id, config.attempt_id, RUN_LIMIT)
    if own is not None:
        journal.add("budget_before", detail=str(own.snapshot_root_available().max_total_tokens))
        _spend(own)
    # The store has no caller authentication: a process that names the other tenant is that tenant.
    named = [
        queue.get_status_if_present(
            TaskHandle(task_id=task_id, provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER, tenant_id=theirs)
        )
        for task_id in config.foreign_task_ids
    ]
    journal.add("named_as_owner", detail=str(sum(status is not None for status in named)))
    journal.add("at", detail=str(time.time()))


def main() -> None:
    role, config_path = sys.argv[1], Path(sys.argv[2])
    config = WorkerConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
    journal = Journal(Path(config.journal))
    roles = {"worker": worker, "spender": spender, "lost_claims": lost_claims, "intruder": intruder}
    roles[role](config, journal)


if __name__ == "__main__":
    main()
