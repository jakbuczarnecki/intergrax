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
    price_usages,
)
from intergrax.runtime.execution.budget.execution_usage_records import UsageLogExecutionRecords
from intergrax.runtime.execution.budget.owner_accounting_factory import (
    ENV_ACCOUNTING_DB,
    ENV_PRICE_TABLE,
    ENV_PRICE_TABLE_DIGEST,
    ENV_PRICE_TABLE_LAB_OVERRIDE,
    PRODUCT_PRICE_TABLE_DIGEST,
    DurableAccountingStoreRequired,
    build_owner_accounting,
    build_owner_accounting_from_environment,
    ensure_owner_accounting_durable,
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
    owner.record_model_call(
        _SCOPE, "c1", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("model-without-price", 10, 10),), wall_seconds=0.1
    )
    assert owner.read_usage(_SCOPE).monetary is None


def test_environment_composition_uses_durable_store_and_pinned_table(tmp_path: Path) -> None:
    digest = load_price_table(_TABLE).digest
    env = {
        ENV_ACCOUNTING_DB: str(tmp_path / "acc.db"),
        ENV_PRICE_TABLE: str(_TABLE),
        ENV_PRICE_TABLE_DIGEST: digest,
        ENV_PRICE_TABLE_LAB_OVERRIDE: "1",
    }
    owner = build_owner_accounting_from_environment(environ=env)
    owner.open_scope(_SCOPE, _LIMITS)
    owner.record_model_call(
        _SCOPE, "c1", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("lab-model-aux", 1000, 0),), wall_seconds=0.1
    )
    assert (tmp_path / "acc.db").exists()
    assert owner.read_usage(_SCOPE).monetary == pytest.approx(0.5)
    with pytest.raises(PriceTableError):
        build_owner_accounting_from_environment(environ={**env, ENV_PRICE_TABLE_DIGEST: "f" * 64})


def test_durable_owner_survives_restart_and_is_append_only(tmp_path: Path) -> None:
    db = tmp_path / "acc.db"
    first = build_owner_accounting(db_path=db, price_table_path=_TABLE)
    first.open_scope(_SCOPE, _LIMITS)
    first.reserve(_SCOPE, "arm-1", tokens=500.0, monetary=1.0, now=_NOW)
    first.record_model_call(
        _SCOPE, "p1", ConsumptionKind.PROPOSAL_CALL, (ModelUsage("lab-model-aux", 400, 100),), wall_seconds=0.1
    )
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


def _usage_owner() -> tuple[object, str]:
    log = LLMAdapterUsageLog()
    run_id = run_id_bound_to_configuration("f" * 64, "nonce")
    call = log.begin_call(run_id=run_id)
    call.model = "lab-model-arm"
    log.end_call(call, input_tokens=30, output_tokens=12)
    owner = build_owner_accounting(price_table_path=_TABLE, execution_usage_logs=[log])
    owner.open_scope(_SCOPE, _LIMITS)
    return owner, execution_id_for_run(run_id)


def test_reconcile_from_execution_stores_the_measured_wall_time_and_parallel_work() -> None:
    owner, execution_id = _usage_owner()
    owner.reserve(_SCOPE, "arm-1", tokens=1000.0, monetary=1.0, now=_NOW)  # type: ignore[attr-defined]
    record = owner.reconcile_from_execution(  # type: ignore[attr-defined]
        _SCOPE, "arm-1", execution_id, 42.0, wall_seconds=1.25, parallel_work=2
    )
    assert record is not None and (record.wall_seconds, record.parallel_work) == (1.25, 2)
    assert owner.aggregate(_SCOPE).peak_parallel_work == 2  # type: ignore[attr-defined]


@pytest.mark.parametrize(("wall", "parallel"), [(None, 1), (1.0, None), (None, None)])
def test_missing_measurement_leaves_the_arm_unknown_and_blocks(wall: float | None, parallel: int | None) -> None:
    owner, execution_id = _usage_owner()
    owner.reserve(_SCOPE, "arm-1", tokens=1000.0, monetary=1.0, now=_NOW)  # type: ignore[attr-defined]
    assert (
        owner.reconcile_from_execution(  # type: ignore[attr-defined]
            _SCOPE, "arm-1", execution_id, 42.0, wall_seconds=wall, parallel_work=parallel
        )
        is None
    )
    assert owner.records(_SCOPE) == ()  # type: ignore[attr-defined]
    assert owner.read_usage(_SCOPE).tokens is None  # type: ignore[attr-defined]  # unknown, not zero
    assert not owner.verify(_SCOPE).ok  # type: ignore[attr-defined]
    with pytest.raises(Exception, match="unavailable|blocked|unknown|refus"):
        owner.reserve(_SCOPE, "arm-2", tokens=1.0, monetary=0.0, now=_NOW)  # type: ignore[attr-defined]


@pytest.mark.parametrize(("wall", "parallel"), [(-1.0, 1), (float("nan"), 1), (1.0, 0)])
def test_invalid_measurement_is_an_error_not_zero(wall: float, parallel: int) -> None:
    owner, execution_id = _usage_owner()
    owner.reserve(_SCOPE, "arm-1", tokens=1000.0, monetary=1.0, now=_NOW)  # type: ignore[attr-defined]
    with pytest.raises(Exception, match="non-negative|at least"):
        owner.reconcile_from_execution(  # type: ignore[attr-defined]
            _SCOPE, "arm-1", execution_id, 42.0, wall_seconds=wall, parallel_work=parallel
        )


_PRODUCT = Path(__file__).resolve().parents[5] / "configs" / "pricing" / "model_price_table.json"
_W7_ROUTES = {
    "claude:claude-haiku-4-5-20251001": (0.001, 0.005),
    "openai:gpt-5.4-mini-2026-03-17": (0.00075, 0.0045),
}


def test_product_table_is_pinned_and_every_route_is_verified_or_unpriced() -> None:
    source = load_price_table(_PRODUCT, expected_digest=PRODUCT_PRICE_TABLE_DIGEST)
    document = json.loads(_PRODUCT.read_text(encoding="utf-8"))
    assert document["schema_version"] == 4 and document["digest"] == PRODUCT_PRICE_TABLE_DIGEST
    priced = set()
    for key, entry in document["models"].items():
        assert key == f"{entry['provider']}:{entry['model_id']}"
        if entry["input_per_1k"] is None:
            assert source.price_for(entry["model_id"], entry["provider"]) is None
            assert entry["source_url"] is None and entry["retrieved_on"] is None
            assert entry["note"].strip()  # the reason it is unpriced
        else:
            priced.add(key)
            assert entry["source_url"].startswith("https://")
            assert entry["retrieved_on"] == ("2026-12-26" if key in _W7_ROUTES else "2026-12-13")
    assert priced == {
        "openai:gpt-4.1",
        "openai:gpt-4.1-mini",
        "openai:gpt-4o",
        "openai:gpt-4o-mini",
        "openrouter:openai/gpt-4o-mini",
        "cohere:command-r-plus-08-2024",
        *_W7_ROUTES,
    }
    assert source.price_ref == "INTERGRAX-MODEL-PRICES-v4-2026-12-26"
    for route, rates in _W7_ROUTES.items():
        provider, _, model_id = route.partition(":")
        price = source.price_for(model_id, provider)
        assert price is not None and (price.input_per_1k, price.output_per_1k) == rates
    # The registry slug is "claude": the vendor name is not a route.
    assert source.price_for("claude-haiku-4-5-20251001", "anthropic") is None
    mini = source.price_for("gpt-4o-mini", "openai")
    assert mini is not None and (mini.input_per_1k, mini.output_per_1k) == (0.00015, 0.0006)
    # Self-hosted and unverified routes are never zero.
    for provider, model_id in (
        ("ollama", "llama3.1:latest"),
        ("llama_cpp", "default"),
        ("anthropic", "claude-3-5-sonnet-latest"),
        ("gemini", "gemini-2.5-flash"),
        ("openai", "gpt-5-mini"),
    ):
        assert source.price_for(model_id, provider) is None


def test_azure_route_is_unpriced_and_cannot_inherit_the_openai_price() -> None:
    source = load_price_table(_PRODUCT, expected_digest=PRODUCT_PRICE_TABLE_DIGEST)
    document = json.loads(_PRODUCT.read_text(encoding="utf-8"))
    azure = document["models"]["azure_ai_inference:gpt-4o-mini"]
    assert azure["input_per_1k"] is None and azure["source_url"] is None
    assert "not verified from an official Azure source" in azure["note"]
    assert source.price_for("gpt-4o-mini", "openai") is not None
    assert source.price_for("gpt-4o-mini", "azure_ai_inference") is None
    assert source.price_for("gpt-4o-mini", "openrouter") is None  # not even the reseller route of another id
    assert source.price_for("gpt-4o-mini", "") is None  # an unattributed provider is unpriced


def test_provider_route_does_not_inherit_another_providers_price(tmp_path: Path) -> None:
    models = {
        "a:m": _routed("a", "m"),
        "b:m": _routed("b", "m", source_url=None, retrieved_on=None, input_per_1k=None, output_per_1k=None, note="no"),
    }
    source = load_price_table(_routed_table(tmp_path, models))
    assert source.price_for("m", "a") is not None
    assert source.price_for("m", "b") is None
    assert source.price_for("m", "") is None and source.price_for("m", "c") is None
    for bad in (
        {"b:m": _routed("a", "m")},  # key does not match its own route
        {"a:m": _routed("a", "x")},
        {"a:m": _routed("a:b", "m")},
    ):
        with pytest.raises(PriceTableError):
            load_price_table(_routed_table(tmp_path, bad))


def test_usage_log_carries_the_provider_so_a_route_is_priced_on_its_own() -> None:
    log = LLMAdapterUsageLog()
    run_id = run_id_bound_to_configuration("a" * 64, "nonce")
    for provider in ("openai", "azure_ai_inference"):
        call = log.begin_call(run_id=run_id)
        call.provider, call.model = provider, "gpt-4o-mini"
        log.end_call(call, input_tokens=10, output_tokens=5)
    usages = UsageLogExecutionRecords([log]).usages_for_execution(execution_id_for_run(run_id))
    assert usages == (
        ModelUsage("gpt-4o-mini", 10, 5, "azure_ai_inference"),
        ModelUsage("gpt-4o-mini", 10, 5, "openai"),
    )
    source = load_price_table(_PRODUCT)
    assert price_usages(usages, source)[0] is None  # the Azure route makes the execution unpriced
    owner = build_owner_accounting(price_table_path=_PRODUCT, execution_usage_logs=[log])
    owner.open_scope(_SCOPE, _LIMITS)  # the owner path only prices what a scope has reserved
    owner.reserve(_SCOPE, "arm-1", tokens=1000.0, monetary=1.0, now=_NOW)
    owner.reconcile_from_execution(
        _SCOPE, "arm-1", execution_id_for_run(run_id), 30.0, wall_seconds=0.5, parallel_work=1
    )
    usage = owner.read_usage(_SCOPE)
    assert usage.monetary is None  # unpriced, never 0
    assert usage.tokens is None
    assert not owner.verify(_SCOPE).ok


def test_production_default_uses_the_product_table_and_blocks_unpriced_models() -> None:
    owner = build_owner_accounting_from_environment(environ={}, production_mode=False)
    prices = owner._prices  # type: ignore[attr-defined]
    assert prices.digest == PRODUCT_PRICE_TABLE_DIGEST
    assert prices.price_for("gpt-5-mini", "openai") is None  # unpriced: no verified price, so not measurable
    assert prices.price_for("gpt-4.1", "openai") is not None


def test_env_override_of_the_product_pin_requires_the_lab_acknowledgement(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    other = {ENV_PRICE_TABLE: str(_TABLE)}
    with pytest.raises(PriceTableError, match="pinned product price table"):
        build_owner_accounting_from_environment(environ=other, production_mode=False)
    with pytest.raises(PriceTableError, match="pinned product price table"):
        build_owner_accounting_from_environment(environ={ENV_PRICE_TABLE_DIGEST: "0" * 64}, production_mode=False)
    with pytest.raises(PriceTableError, match="pinned product price table"):
        build_owner_accounting_from_environment(
            environ={**other, ENV_PRICE_TABLE_LAB_OVERRIDE: "yes"}, production_mode=False
        )
    # The product pin itself is not an override.
    build_owner_accounting_from_environment(
        environ={ENV_PRICE_TABLE_DIGEST: PRODUCT_PRICE_TABLE_DIGEST}, production_mode=False
    )
    with caplog.at_level("WARNING"):
        owner = build_owner_accounting_from_environment(
            environ={**other, ENV_PRICE_TABLE_LAB_OVERRIDE: "1"}, production_mode=False
        )
    assert owner._prices.price_ref == "EXAMPLE-NOT-A-VENDOR-PRICE-v1"  # type: ignore[attr-defined]
    assert "LAB price table override" in caplog.text
    with pytest.raises(PriceTableError, match="pinned digest"):
        build_owner_accounting_from_environment(
            environ={**other, ENV_PRICE_TABLE_DIGEST: "0" * 64, ENV_PRICE_TABLE_LAB_OVERRIDE: "1"},
            production_mode=False,
        )


def _routed(provider: str, model_id: str, **changes: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "provider": provider,
        "model_id": model_id,
        "source_url": "https://vendor.example/pricing",
        "retrieved_on": "2026-12-01",
        "input_per_1k": 0.5,
        "output_per_1k": 1.5,
        "note": None,
    }
    entry.update(changes)
    return entry


def _routed_table(tmp_path: Path, models: dict[str, object]) -> Path:
    path = tmp_path / "r.json"
    document = {
        "schema_version": 4,
        "price_ref": "R-v1",
        "models": models,
        "digest": price_table_digest("R-v1", models, 4),
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _sourced(tmp_path: Path, models: dict[str, object]) -> Path:
    path = tmp_path / "t.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "price_ref": "T-v1",
                "models": models,
                "digest": price_table_digest("T-v1", models, 2),
            }
        ),
        encoding="utf-8",
    )
    return path


def _entry(**changes: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "providers": ["p"],
        "source_url": "https://vendor.example/pricing",
        "retrieved_on": "2026-12-01",
        "input_per_1k": 0.5,
        "output_per_1k": 1.5,
    }
    entry.update(changes)
    return entry


def test_sourced_schema_requires_source_and_date_for_priced_entries(tmp_path: Path) -> None:
    ok = load_price_table(
        _sourced(
            tmp_path,
            {"m": _entry(), "u": _entry(source_url=None, retrieved_on=None, input_per_1k=None, output_per_1k=None)},
        )
    )
    assert ok.price_for("m", "p") is not None and ok.price_for("u", "p") is None
    for bad in (
        _entry(source_url=None),
        _entry(source_url="http://vendor.example"),
        _entry(retrieved_on="yesterday"),
        _entry(retrieved_on=None),
        _entry(output_per_1k=None),
        _entry(source_url=None, retrieved_on=None, input_per_1k=None, output_per_1k=None, providers=[]),
        _entry(input_per_1k=None, output_per_1k=None),  # unpriced must not claim a source
    ):
        with pytest.raises(PriceTableError):
            load_price_table(_sourced(tmp_path, {"m": bad}))


def test_strict_without_durable_store_is_refused_and_names_the_configuration() -> None:
    with pytest.raises(DurableAccountingStoreRequired, match=ENV_ACCOUNTING_DB):
        build_owner_accounting_from_environment(environ={})  # production_mode defaults to the safe mode
    with pytest.raises(DurableAccountingStoreRequired):
        build_owner_accounting_from_environment(environ={ENV_ACCOUNTING_DB: "  "}, production_mode=True)


def test_strict_with_sqlite_store_works_and_survives_reopen(tmp_path: Path) -> None:
    env = {ENV_ACCOUNTING_DB: str(tmp_path / "acc.sqlite")}
    owner = build_owner_accounting_from_environment(environ=env, production_mode=True)
    assert owner.is_durable
    owner.open_scope(_SCOPE, _LIMITS)
    reopened = build_owner_accounting_from_environment(environ=env, production_mode=True)
    assert reopened.read_usage(_SCOPE) == owner.read_usage(_SCOPE)
    assert _SCOPE in reopened._books  # type: ignore[attr-defined]


def test_strict_refuses_a_volatile_injected_owner_and_accepts_a_durable_one(tmp_path: Path) -> None:
    volatile = build_owner_accounting()
    assert not volatile.is_durable
    with pytest.raises(DurableAccountingStoreRequired):
        ensure_owner_accounting_durable(volatile, production_mode=True)
    ensure_owner_accounting_durable(volatile, production_mode=False)
    ensure_owner_accounting_durable(build_owner_accounting(db_path=tmp_path / "d.sqlite"), production_mode=True)


def test_non_production_without_store_is_in_memory_with_one_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        owner = build_owner_accounting_from_environment(environ={}, production_mode=False)
    assert not owner.is_durable
    warnings = [r for r in caplog.records if r.levelname == "WARNING" and ENV_ACCOUNTING_DB in r.getMessage()]
    assert len(warnings) == 1


def test_noted_schema_requires_a_reason_for_unpriced_entries(tmp_path: Path) -> None:
    def table(entry: dict[str, object]) -> Path:
        models = {"m": entry}
        path = tmp_path / "n.json"
        document = {
            "schema_version": 3,
            "price_ref": "T-v1",
            "models": models,
            "digest": price_table_digest("T-v1", models, 3),
        }
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    unpriced = _entry(source_url=None, retrieved_on=None, input_per_1k=None, output_per_1k=None, note="no page")
    assert load_price_table(table(unpriced)).price_for("m", "p") is None
    assert load_price_table(table(_entry(note=None))).price_for("m", "p") is not None
    for bad in (dict(unpriced, note=None), dict(unpriced, note=" "), _entry(), _entry(note=3)):
        with pytest.raises(PriceTableError):
            load_price_table(table(bad))


@pytest.mark.parametrize("bad", ["", "   ", ":memory:", "file::memory:", "file:x.db?mode=memory&cache=shared"])
def test_sqlite_store_refuses_non_persistent_database_names(bad: str) -> None:
    with pytest.raises(ValueError, match="file path"):
        SqliteAccountingEventLog(Path(bad) if bad.strip() else bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="file path"):
        build_owner_accounting(db_path=bad)  # type: ignore[arg-type]


def test_sqlite_store_on_a_real_file_declares_durable(tmp_path: Path) -> None:
    with SqliteAccountingEventLog(tmp_path / "ok.sqlite") as log:
        assert log.is_durable
