# © Artur Czarnecki. All rights reserved.

"""AHS-XP-02 acceptance fixes: price table loader, durable owner store, execution usage records."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.llm_adapters.base.usage_log import LLMAdapterUsageLog
from intergrax.runtime.execution.budget.aggregate_accounting import (
    AccountingLimits,
    AccountingScope,
    ConsumptionKind,
    ModelUsage,
)
from intergrax.runtime.execution.budget.execution_usage_records import UsageLogExecutionRecords
from intergrax.runtime.execution.budget.owner_accounting_factory import (
    ENV_ACCOUNTING_DB,
    ENV_PRICE_TABLE,
    ENV_PRICE_TABLE_DIGEST,
    build_owner_accounting,
    build_owner_accounting_from_environment,
)
from intergrax.runtime.execution.budget.price_table import PriceTableError, load_price_table, price_table_digest
from intergrax.runtime.execution.budget.sqlite_accounting_store import SqliteAccountingEventLog
from intergrax.runtime.task.root_execution_port import execution_id_for_run, run_id_bound_to_configuration

pytestmark = pytest.mark.unit

_TABLE = Path(__file__).resolve().parents[4] / "fixtures" / "ahs_xp_02" / "example_price_table.json"
_SCOPE = AccountingScope("tenant-a", "ws-a", "scope/lab")
_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_LIMITS = AccountingLimits(5, 100_000.0, 50.0, _NOW + timedelta(hours=1))


def _write(tmp_path: Path, **changes: object) -> Path:
    document = json.loads(_TABLE.read_text(encoding="utf-8"))
    document.update(changes)
    path = tmp_path / "table.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_example_table_loads_with_version_and_digest() -> None:
    source = load_price_table(_TABLE)
    assert source.price_ref == "EXAMPLE-NOT-A-VENDOR-PRICE-v1"
    price = source.price_for("lab-model-arm")
    assert price is not None and price.price_ref == source.price_ref
    assert source.price_for("model-without-price") is None
    assert load_price_table(_TABLE, expected_digest=source.digest).digest == source.digest


def test_tampered_malformed_and_unpinned_tables_are_refused(tmp_path: Path) -> None:
    models = json.loads(_TABLE.read_text(encoding="utf-8"))["models"]
    models["lab-model-arm"]["input_per_1k"] = 0.0
    with pytest.raises(PriceTableError):
        load_price_table(_write(tmp_path, models=models))  # content changed, digest not
    with pytest.raises(PriceTableError):
        load_price_table(_TABLE, expected_digest="0" * 64)
    with pytest.raises(PriceTableError):
        load_price_table(_write(tmp_path, schema_version=2))
    bad = {"m": {"input_per_1k": -1.0, "output_per_1k": 1.0}}
    with pytest.raises(PriceTableError):
        load_price_table(_write(tmp_path, models=bad, digest=price_table_digest("EXAMPLE-NOT-A-VENDOR-PRICE-v1", bad)))
    with pytest.raises(PriceTableError):
        load_price_table(tmp_path / "missing.json")


def test_unpriced_model_stays_unknown_with_the_file_source() -> None:
    owner = build_owner_accounting(price_table_path=_TABLE)
    owner.open_scope(_SCOPE, _LIMITS)
    owner.record_model_call(_SCOPE, "c1", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("model-without-price", 10, 10),))
    assert owner.read_usage(_SCOPE).monetary is None


def test_environment_composition_uses_durable_store_and_pinned_table(tmp_path: Path) -> None:
    digest = load_price_table(_TABLE).digest
    env = {ENV_ACCOUNTING_DB: str(tmp_path / "acc.db"), ENV_PRICE_TABLE: str(_TABLE), ENV_PRICE_TABLE_DIGEST: digest}
    owner = build_owner_accounting_from_environment(environ=env)
    owner.open_scope(_SCOPE, _LIMITS)
    owner.record_model_call(_SCOPE, "c1", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("lab-model-aux", 1000, 0),))
    assert (tmp_path / "acc.db").exists()
    assert owner.read_usage(_SCOPE).monetary == pytest.approx(0.5)
    with pytest.raises(PriceTableError):
        build_owner_accounting_from_environment(environ={**env, ENV_PRICE_TABLE_DIGEST: "f" * 64})


def test_durable_owner_survives_restart_and_is_append_only(tmp_path: Path) -> None:
    db = tmp_path / "acc.db"
    first = build_owner_accounting(db_path=db, price_table_path=_TABLE)
    first.open_scope(_SCOPE, _LIMITS)
    first.reserve(_SCOPE, "arm-1", tokens=500.0, monetary=1.0, now=_NOW)
    first.record_model_call(_SCOPE, "p1", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("lab-model-aux", 400, 100),))
    before = first.read_usage(_SCOPE)
    first._store.close()  # type: ignore[attr-defined]

    second = build_owner_accounting(db_path=db, price_table_path=_TABLE)
    assert second.read_usage(_SCOPE) == before  # the reservation is still charged after restart
    assert [r.record_id for r in second.records(_SCOPE)] == ["p1"]
    second.open_scope(_SCOPE, _LIMITS)  # reopening with the same limits is idempotent
    with pytest.raises(Exception, match="already accounted"):
        second.reserve(_SCOPE, "arm-1", tokens=1.0, monetary=0.0, now=_NOW)
    second._store.close()  # type: ignore[attr-defined]

    with SqliteAccountingEventLog(db) as store, pytest.raises(sqlite3.DatabaseError):
        store._connect().execute("DELETE FROM aggregate_accounting_events")
    with SqliteAccountingEventLog(db) as store, pytest.raises(sqlite3.DatabaseError):
        store._connect().execute("UPDATE aggregate_accounting_events SET payload = '{}'")


def test_usage_log_records_resolve_by_execution_id_and_unattributed_usage_is_unpriceable() -> None:
    log = LLMAdapterUsageLog()
    run_id = run_id_bound_to_configuration("d" * 64, "nonce")
    call = log.begin_call(run_id=run_id)
    call.model = "lab-model-arm"
    log.end_call(call, input_tokens=30, output_tokens=12)
    records = UsageLogExecutionRecords([log])
    assert records.usages_for_execution(execution_id_for_run(run_id)) == (ModelUsage("lab-model-arm", 30, 12),)
    assert records.usages_for_execution("exec_" + "0" * 32) == ()  # no recorded call
    other = run_id_bound_to_configuration("e" * 64, "nonce")
    unattributed = log.begin_call(run_id=other)
    log.end_call(unattributed, input_tokens=1, output_tokens=1)  # model unknown
    assert records.usages_for_execution(execution_id_for_run(other)) is None
