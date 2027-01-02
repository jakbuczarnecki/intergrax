# © Artur Czarnecki. All rights reserved.

"""IIS-W8-02: queue worker processes charging one Run budget through one ledger file (one host)."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.contracts.execution_identity import mint_attempt_id, mint_run_id
from intergrax.queueing.contracts.task_queue import TaskStatus
from intergrax.runtime.execution.budget.run_budget_ledger_selection import (
    ENV_RUN_BUDGET_LEDGER_DB,
    compose_configured_run_budget_ledger_factory,
)
from tests.integration.distributed._w8_journal import require_distributed_execution
from tests.integration.distributed._w8_runner import Topology
from tests.integration.distributed._w8_worker import BUDGET_TASK, RUN_LIMIT, TOKENS_PER_TASK

pytestmark = [pytest.mark.integration, pytest.mark.network]

_TENANT = "t-budget"
# 50 tokens in steps of 7: seven charges fit, one token stays.
_ADMITTED = 7
_REMAINING = 50 - _ADMITTED * TOKENS_PER_TASK


def _remaining(ledger_db: str, run_id: str, attempt_id: str) -> int | None:
    factory = compose_configured_run_budget_ledger_factory(RUN_LIMIT, environ={ENV_RUN_BUDGET_LEDGER_DB: ledger_db})
    assert factory is not None
    ledger = factory.create_ledger(tenant_id=_TENANT, run_id=run_id, attempt_id=attempt_id)
    return ledger.snapshot_root_available().max_total_tokens


def test_worker_processes_share_exact_totals_and_one_limit(topology: Topology, tmp_path: Path) -> None:
    budget_db = str(tmp_path / "budget.sqlite")
    run_id, attempt_id = str(mint_run_id()), str(mint_attempt_id())
    handles = [
        topology.enqueue(_TENANT, BUDGET_TASK, f"t{number}", run_id=run_id, attempt_id=attempt_id)
        for number in range(10)
    ]
    for _ in range(2):
        topology.spawn("worker", topology.config(rendezvous_processes=2), {ENV_RUN_BUDGET_LEDGER_DB: budget_db})

    topology.wait_terminal(handles)

    assert [topology.status(handle) for handle in handles] == [TaskStatus.SUCCEEDED] * 10
    assert len(require_distributed_execution(topology.journal.events())) == 2
    assert len(topology.journal.events("spent")) == _ADMITTED
    assert len(topology.journal.events("refused")) == 10 - _ADMITTED
    assert _remaining(budget_db, run_id, attempt_id) == _REMAINING


def test_a_different_or_missing_setting_is_not_covered_by_the_shared_limit(topology: Topology, tmp_path: Path) -> None:
    shared, other = str(tmp_path / "shared.sqlite"), str(tmp_path / "other.sqlite")
    run_id, attempt_id = str(mint_run_id()), str(mint_attempt_id())
    config = topology.config(tenant=_TENANT, run_id=run_id, attempt_id=attempt_id, rendezvous_processes=3)
    processes = [
        topology.spawn("spender", config, {ENV_RUN_BUDGET_LEDGER_DB: path}) for path in (shared, shared, other, "")
    ]
    topology.run_to_end(processes)

    # Stated effect: a worker on another file gets its own full limit; nothing detects it, and the
    # Run as a whole spends twice what the shared ledger shows.
    assert len(topology.journal.events("spent")) == 2 * _ADMITTED
    assert _remaining(shared, run_id, attempt_id) == _remaining(other, run_id, attempt_id) == _REMAINING
    # Missing setting: no durable ledger at all, so nothing there limits or records that worker.
    assert len(topology.journal.events("no_ledger")) == 1
