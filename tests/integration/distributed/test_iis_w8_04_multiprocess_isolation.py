# © Artur Czarnecki. All rights reserved.

"""IIS-W8-04: one tenant's process against another tenant's rows, ledger entry and budget (one host).

Isolation is by the tenant argument of the store calls. The processes share one database role and
the ledger files, so this is no isolation against a process that names the other tenant.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.contracts.execution_identity import mint_attempt_id, mint_run_id
from intergrax.queueing.contracts.task_queue import TaskStatus
from intergrax.queueing.providers.document_store.document_store_task_queue import TaskRowClaimContext
from intergrax.runtime.execution.budget.run_budget_ledger_selection import (
    ENV_RUN_BUDGET_LEDGER_DB,
    compose_configured_run_budget_ledger_factory,
)
from tests.integration.distributed._w8_runner import Topology
from tests.integration.distributed._w8_worker import PURE_TASK, RUN_LIMIT, TOKENS_PER_TASK, _spend

pytestmark = [pytest.mark.integration, pytest.mark.network]

_OWNER = "t-owner"
_OTHER = "t-other"


def test_the_other_tenant_can_neither_read_nor_settle(topology: Topology, tmp_path: Path) -> None:
    budget_db = str(tmp_path / "budget.sqlite")
    run_id, attempt_id = str(mint_run_id()), str(mint_attempt_id())
    factory = compose_configured_run_budget_ledger_factory(RUN_LIMIT, environ={ENV_RUN_BUDGET_LEDGER_DB: budget_db})
    assert factory is not None
    owner_budget = factory.create_ledger(tenant_id=_OWNER, run_id=run_id, attempt_id=attempt_id)
    assert _spend(owner_budget)

    running = topology.enqueue(_OWNER, PURE_TASK, "running")
    [(claimed, _)] = topology.queue.claim_pending(
        tenant_id=_OWNER, limit=1, claim_context=TaskRowClaimContext(owner_id="owner", lease_seconds=120)
    )
    assert claimed.task_id == running.task_id
    pending = topology.enqueue(_OWNER, PURE_TASK, "pending")
    own = topology.enqueue(_OTHER, PURE_TASK, "own")
    ids = [running.task_id, pending.task_id]

    topology.run_to_end(
        [
            topology.spawn(
                "intruder",
                topology.config(
                    tenant=_OTHER,
                    other_tenant=_OWNER,
                    foreign_task_ids=ids,
                    foreign_key=f"{PURE_TASK}:key-running",
                    run_id=run_id,
                    attempt_id=attempt_id,
                ),
                {ENV_RUN_BUDGET_LEDGER_DB: budget_db},
            )
        ]
    )

    def seen(kind: str) -> list[str]:
        return [event.detail for event in topology.journal.events(kind)]

    assert seen("status") == ["None", "None"]
    assert seen("result") == ["None", "None"]
    assert seen("cancel") == ["False", "False"]
    assert len(seen("renew_refused")) == 2
    assert seen("listed") == [own.task_id]
    assert seen("ledger_status") == ["None"]
    assert seen("claimed") == [_OTHER]
    # Nothing was written to the owner's rows or budget.
    assert topology.status(running) is TaskStatus.RUNNING
    assert topology.status(pending) is TaskStatus.PENDING
    assert seen("budget_before") == [str(RUN_LIMIT.max_total_tokens)]
    assert owner_budget.snapshot_root_available().max_total_tokens == 50 - TOKENS_PER_TASK
    # Stated limit: naming the owner is enough to read its rows; there is no caller authentication.
    assert seen("named_as_owner") == ["2"]
