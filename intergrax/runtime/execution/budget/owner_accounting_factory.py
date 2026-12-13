# © Artur Czarnecki. All rights reserved.

"""Production composition of the aggregate accounting owner (AHS-XP-02).

The durable store and the versioned price table are configured by path (environment or explicit
arguments). Without a configured price table the price source is empty: every model is unpriced,
its cost is not measurable and admission blocks. The production price table is supplied with the
protocol approval; no price is invented here.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from intergrax.runtime.execution.budget.aggregate_accounting import (
    AccountingEventLog,
    ExecutionAggregateAccounting,
    ExecutionUsageRecords,
    InMemoryAccountingEventLog,
    NoExecutionUsageRecords,
    PriceSource,
    StaticPriceSource,
)
from intergrax.runtime.execution.budget.execution_usage_records import (
    RunModelUsageLog,
    UsageLogExecutionRecords,
)
from intergrax.runtime.execution.budget.price_table import load_price_table
from intergrax.runtime.execution.budget.sqlite_accounting_store import SqliteAccountingEventLog

ENV_ACCOUNTING_DB = "INTERGRAX_AGGREGATE_ACCOUNTING_DB"
ENV_PRICE_TABLE = "INTERGRAX_PRICE_TABLE"
ENV_PRICE_TABLE_DIGEST = "INTERGRAX_PRICE_TABLE_DIGEST"


def build_owner_accounting(
    *,
    db_path: Path | None = None,
    price_table_path: Path | None = None,
    price_table_digest: str | None = None,
    execution_usage_logs: Sequence[RunModelUsageLog] = (),
) -> ExecutionAggregateAccounting:
    """Owner over a durable SQLite store when ``db_path`` is given, else an in-memory store."""
    prices: PriceSource = (
        StaticPriceSource()
        if price_table_path is None
        else load_price_table(price_table_path, expected_digest=price_table_digest)
    )
    store: AccountingEventLog = InMemoryAccountingEventLog() if db_path is None else SqliteAccountingEventLog(db_path)
    records: ExecutionUsageRecords = (
        UsageLogExecutionRecords(execution_usage_logs) if execution_usage_logs else NoExecutionUsageRecords()
    )
    return ExecutionAggregateAccounting(prices, store=store, execution_records=records)


def build_owner_accounting_from_environment(
    *,
    execution_usage_logs: Sequence[RunModelUsageLog] = (),
    environ: Mapping[str, str] | None = None,
) -> ExecutionAggregateAccounting:
    """Production default: the configured durable store and price table, fail closed when unset."""
    env = os.environ if environ is None else environ
    db = env.get(ENV_ACCOUNTING_DB, "").strip()
    table = env.get(ENV_PRICE_TABLE, "").strip()
    pin = env.get(ENV_PRICE_TABLE_DIGEST, "").strip()
    return build_owner_accounting(
        db_path=Path(db) if db else None,
        price_table_path=Path(table) if table else None,
        price_table_digest=pin or None,
        execution_usage_logs=execution_usage_logs,
    )
