# © Artur Czarnecki. All rights reserved.

"""Explicit selection of the durable run budget ledger (IIS-W8-02).

Unset, nothing changes: the host keeps its in-memory ledger. Set to a SQLite file path, every process
of one host that is given the same file shares one ledger state per Run. Not covered: several hosts.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.runtime.execution.budget.aggregate_accounting import PriceSource
from intergrax.runtime.execution.budget.persistence import (
    DurableRunBudgetLedgerFactory,
    KvRunBudgetPersistence,
    SharedDurableExecutionBudgetLedger,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget

ENV_RUN_BUDGET_LEDGER_DB = "INTERGRAX_RUN_BUDGET_LEDGER_DB"


def compose_configured_run_budget_ledger_factory(
    run_budget: RunBudget | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    cost_limit_micros: int | None = None,
    prices: PriceSource | None = None,
) -> DurableRunBudgetLedgerFactory | None:
    """The durable ledger factory over the configured file; ``None`` when the setting is unset.

    A configured store that cannot be opened raises; there is no in-memory fallback.
    """
    raw = (os.environ if environ is None else environ).get(ENV_RUN_BUDGET_LEDGER_DB, "").strip()
    if not raw:
        return None
    if raw == ":memory:" or raw.startswith("file:"):
        raise ValueError(f"{ENV_RUN_BUDGET_LEDGER_DB} needs a file path, not {raw!r}")
    return DurableRunBudgetLedgerFactory(
        persistence=KvRunBudgetPersistence(SqliteDistributedKVStore(Path(raw))),
        default_run_budget=run_budget,
        cost_limit_micros=cost_limit_micros,
        prices=prices,
        ledger_class=SharedDurableExecutionBudgetLedger,
    )
