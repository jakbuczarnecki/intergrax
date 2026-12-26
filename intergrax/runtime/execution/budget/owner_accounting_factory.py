# © Artur Czarnecki. All rights reserved.

"""Production composition of the aggregate accounting owner (AHS-XP-02).

The durable store and the versioned price table are configured by path (environment or explicit
arguments). Without an explicitly configured price table the product table
(``configs/pricing/model_price_table.json``, pinned by ``PRODUCT_PRICE_TABLE_DIGEST``) is used when
that file is present, else the price source is empty. A model without a verified price is unpriced:
its cost is not measurable and admission blocks. No price is invented here.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from intergrax.runtime.execution.budget.aggregate_accounting import (
    AccountingEventLog,
    AggregateAccountingError,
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
from intergrax.runtime.execution.budget.price_table import PriceTableError, load_price_table
from intergrax.runtime.execution.budget.sqlite_accounting_store import SqliteAccountingEventLog

PRODUCT_PRICE_TABLE_PATH = Path(__file__).resolve().parents[4] / "configs" / "pricing" / "model_price_table.json"
# Pin of the product table; changes only together with a reviewed update of the table's prices.
PRODUCT_PRICE_TABLE_DIGEST = "e47ef905754082e73da2f07b7d87e75fbd987b8d616a5bc8d2162e312fa915f4"

_LOGGER = logging.getLogger(__name__)

DURABLE_ACCOUNTING_STORE_REQUIRED_MSG = (
    "durable aggregate accounting store required in production mode: set "
    "INTERGRAX_AGGREGATE_ACCOUNTING_DB to a SQLite file path or inject an owner over a durable store"
)

ENV_ACCOUNTING_DB = "INTERGRAX_AGGREGATE_ACCOUNTING_DB"
ENV_PRICE_TABLE = "INTERGRAX_PRICE_TABLE"
ENV_PRICE_TABLE_DIGEST = "INTERGRAX_PRICE_TABLE_DIGEST"
# A table or pin other than the product pin is accepted only with this explicit LAB acknowledgement.
ENV_PRICE_TABLE_LAB_OVERRIDE = "INTERGRAX_PRICE_TABLE_LAB_OVERRIDE"


class DurableAccountingStoreRequired(AggregateAccountingError):
    """Production mode has no durable aggregate accounting store; nothing was composed."""


def ensure_owner_accounting_durable(owner: ExecutionAggregateAccounting, *, production_mode: bool) -> None:
    """Refuse a volatile owner in production mode (durability is declared by its store)."""
    if production_mode and not owner.is_durable:
        raise DurableAccountingStoreRequired(DURABLE_ACCOUNTING_STORE_REQUIRED_MSG)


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


def _configured_price_table(env: Mapping[str, str]) -> tuple[Path | None, str | None]:
    """The price table and pin in effect: the pinned product table unless a LAB override is set."""
    table = env.get(ENV_PRICE_TABLE, "").strip()
    pin = env.get(ENV_PRICE_TABLE_DIGEST, "").strip()
    overriding = bool(table) or bool(pin and pin != PRODUCT_PRICE_TABLE_DIGEST)
    if overriding:
        if env.get(ENV_PRICE_TABLE_LAB_OVERRIDE, "").strip() != "1":
            raise PriceTableError(
                f"the pinned product price table cannot be replaced by {ENV_PRICE_TABLE} or "
                f"{ENV_PRICE_TABLE_DIGEST} without {ENV_PRICE_TABLE_LAB_OVERRIDE}=1 (LAB mode)"
            )
        _LOGGER.warning("LAB price table override in effect: the product price table pin is not used")
    if table:
        table_path: Path | None = Path(table)
        table_pin: str | None = pin or None
    elif PRODUCT_PRICE_TABLE_PATH.is_file():
        table_path, table_pin = PRODUCT_PRICE_TABLE_PATH, pin or PRODUCT_PRICE_TABLE_DIGEST
    else:
        table_path, table_pin = None, None
    return table_path, table_pin


def load_configured_price_source(environ: Mapping[str, str] | None = None) -> PriceSource:
    """The one price source of this process, shared by accounting, ledger composition and routing.

    Without a table every route is unpriced; nothing is filled in.
    """
    table_path, table_pin = _configured_price_table(os.environ if environ is None else environ)
    if table_path is None:
        return StaticPriceSource()
    return load_price_table(table_path, expected_digest=table_pin)


def build_owner_accounting_from_environment(
    *,
    execution_usage_logs: Sequence[RunModelUsageLog] = (),
    environ: Mapping[str, str] | None = None,
    production_mode: bool = True,
) -> ExecutionAggregateAccounting:
    """Owner over the configured durable store and price table.

    With ``production_mode`` (the default) an unset ``INTERGRAX_AGGREGATE_ACCOUNTING_DB`` raises
    ``DurableAccountingStoreRequired``; no in-memory fallback exists. With ``production_mode=False`` an
    unset store yields an explicit in-memory store (records are lost on restart) and one warning is logged.
    """
    env = os.environ if environ is None else environ
    db = env.get(ENV_ACCOUNTING_DB, "").strip()
    if not db:
        if production_mode:
            raise DurableAccountingStoreRequired(DURABLE_ACCOUNTING_STORE_REQUIRED_MSG)
        _LOGGER.warning(
            "INTERGRAX_AGGREGATE_ACCOUNTING_DB is unset: aggregate accounting is in-memory and "
            "its records are lost on restart (non-production only)"
        )
    table_path, table_pin = _configured_price_table(env)
    return build_owner_accounting(
        db_path=Path(db) if db else None,
        price_table_path=table_path,
        price_table_digest=table_pin,
        execution_usage_logs=execution_usage_logs,
    )
