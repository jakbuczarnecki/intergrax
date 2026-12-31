# © Artur Czarnecki. All rights reserved.

"""One run budget across several processes of one host and across a restart (IIS-W8-02)."""

from __future__ import annotations

import multiprocessing
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id
from intergrax.runtime.execution.budget.ledger import ROOT_BUDGET_POOL_PARENT, ExecutionBudgetLedger
from intergrax.runtime.execution.budget.models import (
    BudgetUsageTotals,
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
    ExecutionBudgetError,
    ExecutionBudgetReservationError,
)
from intergrax.runtime.execution.budget.persistence import (
    RunBudgetPersistenceError,
    StaleRunBudgetSnapshotWriteError,
)
from intergrax.runtime.execution.budget.run_budget_ledger_selection import (
    ENV_RUN_BUDGET_LEDGER_DB,
    compose_configured_run_budget_ledger_factory,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget

pytestmark = pytest.mark.unit

_PROCESSES = 4
_TIMEOUT_SECONDS = 90
_LIMIT = RunBudget(max_total_tokens=100, max_llm_calls=100)


def _open(db: str, run_id: str, attempt_id: str) -> ExecutionBudgetLedger:
    factory = compose_configured_run_budget_ledger_factory(_LIMIT, environ={ENV_RUN_BUDGET_LEDGER_DB: db})
    assert factory is not None
    return factory.create_ledger(tenant_id="t1", run_id=run_id, attempt_id=attempt_id)


def _reserve(tokens: int) -> ChildBudgetAllocationDecision:
    return ChildBudgetAllocationDecision(
        mode=ExecutionBudgetAllocationMode.RESERVED,
        reservation_request=RunBudget(max_total_tokens=tokens),
    )


def _spend(db, run_id, attempt_id, barrier, results) -> None:
    ledger = _open(db, run_id, attempt_id)
    participant = mint_execution_id()
    ledger.ensure_shared_participant(participant, parent_execution_id=ROOT_BUDGET_POOL_PARENT)
    barrier.wait(_TIMEOUT_SECONDS)
    admitted = 0
    for _ in range(10):
        try:
            ledger.consume_budget(participant, BudgetUsageTotals(total_tokens=7))
        except ExecutionBudgetError:
            break
        admitted += 7
    results.put(admitted)


def _grant_and_release(db, run_id, attempt_id, barrier, results) -> None:
    ledger = _open(db, run_id, attempt_id)
    child = mint_execution_id()
    barrier.wait(_TIMEOUT_SECONDS)
    try:
        ledger.grant_child_budget(
            execution_id=child, parent_execution_id=ROOT_BUDGET_POOL_PARENT, decision=_reserve(40)
        )
    except ExecutionBudgetError:
        results.put(None)
        return
    results.put(child)


def _run(target, db: str, run_id, attempt_id) -> list:
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(_PROCESSES)
    results = context.Queue()
    processes = [
        context.Process(target=target, args=(db, run_id, attempt_id, barrier, results)) for _ in range(_PROCESSES)
    ]
    try:
        for process in processes:
            process.start()
        collected = [results.get(timeout=_TIMEOUT_SECONDS) for _ in processes]
        for process in processes:
            process.join(_TIMEOUT_SECONDS)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
    return collected


def test_the_setting_is_off_by_default() -> None:
    assert compose_configured_run_budget_ledger_factory(_LIMIT, environ={}) is None
    with pytest.raises(ValueError):
        compose_configured_run_budget_ledger_factory(_LIMIT, environ={ENV_RUN_BUDGET_LEDGER_DB: ":memory:"})


def test_concurrent_processes_never_spend_more_than_the_limit(tmp_path: Path) -> None:
    db, run_id, attempt_id = str(tmp_path / "budget.sqlite"), mint_run_id(), mint_attempt_id()

    admitted = _run(_spend, db, run_id, attempt_id)

    remaining = _open(db, run_id, attempt_id).snapshot_root_available().max_total_tokens
    assert sum(admitted) == 98
    assert remaining == 2


def test_concurrent_reservations_do_not_overcommit_and_release_once(tmp_path: Path) -> None:
    db, run_id, attempt_id = str(tmp_path / "budget.sqlite"), mint_run_id(), mint_attempt_id()

    granted = [child for child in _run(_grant_and_release, db, run_id, attempt_id) if child is not None]

    restarted = _open(db, run_id, attempt_id)
    other = _open(db, run_id, attempt_id)
    assert len(granted) == 2
    assert restarted.snapshot_root_available().max_total_tokens == 20
    restarted.release_child_budget(granted[0])
    with pytest.raises(ExecutionBudgetReservationError):
        other.release_child_budget(granted[0])
    assert other.snapshot_root_available().max_total_tokens == 60


def test_cancellation_and_a_newer_attempt_refuse_late_work(tmp_path: Path) -> None:
    db, run_id, attempt_id = str(tmp_path / "budget.sqlite"), mint_run_id(), mint_attempt_id()
    worker = _open(db, run_id, attempt_id)
    canceller = _open(db, run_id, attempt_id)
    participant = mint_execution_id()
    worker.ensure_shared_participant(participant, parent_execution_id=ROOT_BUDGET_POOL_PARENT)
    worker.consume_budget(participant, BudgetUsageTotals(total_tokens=30))

    canceller.close_execution(ROOT_BUDGET_POOL_PARENT)

    with pytest.raises(ExecutionBudgetError):
        worker.consume_budget(participant, BudgetUsageTotals(llm_calls=1))
    with pytest.raises(ExecutionBudgetReservationError):
        worker.grant_child_budget(
            execution_id=mint_execution_id(), parent_execution_id=ROOT_BUDGET_POOL_PARENT, decision=_reserve(1)
        )

    newer = _open(db, run_id, mint_attempt_id())
    assert newer.snapshot_root_available().max_total_tokens == 70
    with pytest.raises(StaleRunBudgetSnapshotWriteError):
        worker.snapshot_root_available()
    with pytest.raises(StaleRunBudgetSnapshotWriteError):
        worker.consume_budget(participant, BudgetUsageTotals(total_tokens=1))


def test_an_unreadable_store_refuses_instead_of_starting_from_zero(tmp_path: Path) -> None:
    db, run_id, attempt_id = tmp_path / "budget.sqlite", mint_run_id(), mint_attempt_id()
    ledger = _open(str(db), run_id, attempt_id)
    ledger.ensure_shared_participant(mint_execution_id(), parent_execution_id=ROOT_BUDGET_POOL_PARENT)
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("UPDATE distributed_kv_entries SET value = X'00'")

    with pytest.raises(RunBudgetPersistenceError):
        ledger.snapshot_root_available()
    with pytest.raises(RunBudgetPersistenceError):
        _open(str(db), run_id, attempt_id)
