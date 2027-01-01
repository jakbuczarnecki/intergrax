# © Artur Czarnecki. All rights reserved.

"""SFP-S11-07: cost per run by tenant and scenario; unknown is never zero."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import cast

import pytest
from intergrax.contracts.capability_catalog import CapabilityKind, CapabilitySourceIdentity, CapabilitySourceKind
from intergrax.contracts.capability_catalog.identity_key import CapabilityIdentityKey
from intergrax.contracts.capability_catalog.provenance import CapabilityProvenance
from intergrax.contracts.capability_metering.usage_event import (
    CapabilityUsageEvent,
    CapabilityUsageKind,
    CapabilityUsageOutcome,
)
from intergrax.contracts.execution_identity import RunId, mint_run_id
from intergrax.runtime.execution.budget.aggregate_accounting import ModelPrice, ModelUsage, StaticPriceSource
from pydantic import ValidationError

from agents.scenario_factory.contracts.base import PrincipalRef
from agents.scenario_factory.metering import (
    BillLine,
    HumanRate,
    HumanTimeEntry,
    MeteredPeriod,
    MeteredRun,
    MeteringRefused,
    ModelPricing,
    ModelUseEntry,
    Money,
    ProviderBill,
    ProviderPrice,
    UsageCostStatement,
    UsageMeteringService,
    model_use_of_runs,
    reconcile,
    recorded_run_attributions,
)
from agents.scenario_factory.metering.service import capability_key
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope

pytestmark = pytest.mark.unit

TENANT = "tenant-a"
NOON = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
PERIOD = MeteredPeriod(start="2026-01-01T00:00:00.000000Z", end="2026-02-01T00:00:00.000000Z")
PERSON = PrincipalRef(principal_id="user-lead", actor_kind="HUMAN")
RUN_A, RUN_B, RUN_FREE = str(mint_run_id()), str(mint_run_id()), str(mint_run_id())
ATTRIBUTED = {RUN_A: "scenario-a", RUN_B: "scenario-b"}


def model(use_id: str, run_id: str | None, *usages: ModelUsage, tenant: str = TENANT, at: datetime = NOON):
    return ModelUseEntry(use_id, tenant, run_id, at, usages or None)


def usage(model_id: str = "model-x", tokens: int = 1000) -> ModelUsage:
    return ModelUsage(model_id, tokens, tokens, "vendor-m")


def event(run_id: str | None, quantity: int = 1, tenant: str = TENANT, at: datetime = NOON) -> CapabilityUsageEvent:
    identity = CapabilityIdentityKey(
        kind=CapabilityKind.TOOL,
        source_id="vendor-p",
        source_kind=CapabilitySourceKind.THIRD_PARTY,
        logical_id="ocr.read",
    )
    return CapabilityUsageEvent(
        recorded_at=at,
        tenant_id=tenant,
        identity=identity,
        provenance=CapabilityProvenance(
            source=CapabilitySourceIdentity(source_id="vendor-p", source_kind=CapabilitySourceKind.THIRD_PARTY)
        ),
        usage_kind=CapabilityUsageKind.EXECUTION,
        outcome=CapabilityUsageOutcome.SUCCEEDED,
        quantity=quantity,
        run_id=None if run_id is None else RunId(run_id),
    )


def human(entry_id: str, minutes: int, scenario: str | None = None, run_id: str | None = None) -> HumanTimeEntry:
    return HumanTimeEntry(
        entry_id=entry_id,
        tenant_id=TENANT,
        scenario_id=scenario,
        run_id=run_id,
        role="analyst",
        minutes=minutes,
        occurred_at="2026-01-10T08:00:00.000000Z",
        stated_by=PERSON,
        stated_at="2026-01-11T08:00:00.000000Z",
    )


class Sources:
    def __init__(self, models=(), events=(), people=()) -> None:
        self.models, self.events, self.people = models, events, people

    def model_use(self, tenant_id):
        return self.models

    def provider_use(self, tenant_id):
        return self.events

    def human_time(self, tenant_id):
        return self.people

    def scenarios_of_runs(self, tenant_id):
        return ATTRIBUTED


def service(sources: Sources, *, priced: bool = True) -> UsageMeteringService:
    rate = HumanRate(
        role="analyst",
        rate_ref="rate-1",
        hourly=Money(amount_micros=60_000_000, currency="EUR"),
        stated_by=PERSON,
        stated_at="2026-01-01T00:00:00.000000Z",
    )
    price = ProviderPrice(
        capability_key=capability_key(event(None)),
        price_ref="ocr-1",
        unit_price=Money(amount_micros=250, currency="EUR"),
    )
    pricing = ModelPricing(StaticPriceSource({"model-x": ModelPrice("m-1", 0.001, 0.002)}), "EUR")
    return UsageMeteringService(
        models=sources,
        providers=sources,
        people=sources,
        attributions=sources,
        model_pricing=pricing if priced else None,
        provider_prices=(price,) if priced else (),
        human_rates=(rate,) if priced else (),
    )


def full() -> Sources:
    return Sources(
        models=(model("m-a", RUN_A, usage()), model("m-free", RUN_FREE, usage()), model("m-none", None, usage())),
        events=(event(RUN_B, quantity=4),),
        people=(human("h-a", 30, scenario="scenario-a"), human("h-b", 10, run_id=RUN_B), human("h-x", 1)),
    )


def test_scenario_lines_add_up_to_the_tenant_total_and_nothing_is_lost() -> None:
    statement = service(full()).statement(TENANT, PERIOD)

    by_scenario = {line.scenario_id: line.total.known[0].amount_micros for line in statement.scenarios}
    assert set(by_scenario) == {"scenario-a", "scenario-b", None}
    assert sum(by_scenario.values()) == statement.tenant_total.known[0].amount_micros
    # Two model uses of 3000 micros and one minute of human time belong to no scenario.
    assert by_scenario[None] == 3000 + 3000 + 1_000_000
    assert by_scenario["scenario-a"] == 3000 + 30_000_000
    assert by_scenario["scenario-b"] == 1000 + 10_000_000
    assert statement.tenant_total.complete
    assert {line.run_id for line in statement.runs} == {RUN_A, RUN_B, RUN_FREE}


def test_a_statement_whose_lines_do_not_add_up_is_refused() -> None:
    statement = service(full()).statement(TENANT, PERIOD)

    with pytest.raises(ValidationError):
        UsageCostStatement.sealed(
            tenant_id=TENANT,
            period=PERIOD,
            uses=statement.uses,
            runs=statement.runs,
            scenarios=statement.scenarios[:-1],
            tenant_total=statement.tenant_total,
        )


def test_a_cost_that_is_not_known_is_unknown_by_name_and_never_zero() -> None:
    sources = Sources(
        models=(model("m-a", RUN_A, usage()), model("m-empty", RUN_A)),
        events=(event(RUN_A),),
        people=(human("h-a", 5, scenario="scenario-a"),),
    )

    total = service(sources, priced=False).statement(TENANT, PERIOD).tenant_total

    assert total.known == ()
    assert total.complete is False
    assert len(total.unknown_use_ids) == 4
    assert "m-empty" in total.unknown_use_ids


def test_a_token_count_without_a_price_is_not_a_cost() -> None:
    sources = Sources(models=(model("m-a", RUN_A, usage("model-unpriced", 5000)),))

    (use,) = service(sources).statement(TENANT, PERIOD).uses

    assert use.quantity == 10_000
    assert use.cost is None
    assert "not a cost" in (use.unknown_reason or "")


def test_other_tenants_and_other_times_are_not_metered() -> None:
    sources = Sources(
        models=(
            model("at-start", RUN_A, usage(), at=datetime(2026, 1, 1, tzinfo=UTC)),
            model("at-end", RUN_A, usage(), at=datetime(2026, 2, 1, tzinfo=UTC)),
            model("foreign-use", RUN_A, usage(), tenant="tenant-b"),
        ),
        events=(event(RUN_A, tenant="tenant-b"),),
    )

    statement = service(sources).statement(TENANT, PERIOD)

    assert [use.use_id for use in statement.uses] == ["at-start/0"]
    assert "foreign" not in statement.model_dump_json()


def test_the_same_use_id_twice_counts_once_and_a_conflict_is_refused() -> None:
    same = model("m-a", RUN_A, usage())
    assert len(service(Sources(models=(same, same))).statement(TENANT, PERIOD).uses) == 1

    with pytest.raises(MeteringRefused) as refusal:
        service(Sources(models=(same, model("m-a", RUN_A, usage(tokens=9))))).statement(TENANT, PERIOD)
    assert refusal.value.code == "sfx.metering.conflicting_use"


def test_human_time_is_stated_by_a_person_and_fits_its_run() -> None:
    with pytest.raises(ValidationError):
        HumanTimeEntry.model_validate(
            {**human("h-a", 5).model_dump(), "stated_by": {"principal_id": "agent-1", "actor_kind": "AGENT"}}
        )
    with pytest.raises(MeteringRefused) as refusal:
        service(Sources(people=(human("h-a", 5, scenario="scenario-b", run_id=RUN_A),))).statement(TENANT, PERIOD)
    assert refusal.value.code == "sfx.metering.two_scenarios"


def test_currencies_are_not_converted_or_added() -> None:
    sources = Sources(models=(model("m-a", RUN_A, usage()),), events=(event(RUN_A),))
    metering = UsageMeteringService(
        models=sources,
        providers=sources,
        people=sources,
        attributions=sources,
        model_pricing=ModelPricing(StaticPriceSource({"model-x": ModelPrice("m-1", 0.001, 0.002)}), "USD"),
        provider_prices=(
            ProviderPrice(
                capability_key=capability_key(event(None)),
                price_ref="ocr-1",
                unit_price=Money(amount_micros=250, currency="EUR"),
            ),
        ),
    )

    total = metering.statement(TENANT, PERIOD).tenant_total

    assert [(item.currency, item.amount_micros) for item in total.known] == [("EUR", 250), ("USD", 3000)]


def test_a_float_amount_is_refused() -> None:
    with pytest.raises(ValidationError):
        Money.model_validate({"amount_micros": 1.5, "currency": "EUR"})


class UsageRecords:
    def __init__(self, found) -> None:
        self.found = found

    def usages_for_execution(self, execution_id):
        return self.found


@pytest.mark.parametrize(("recorded", "measured"), [(None, None), ((), None), ((usage(),), (usage(),))])
def test_platform_run_usage_without_a_record_is_not_measured(recorded, measured) -> None:
    (entry,) = model_use_of_runs(UsageRecords(recorded), (MeteredRun(TENANT, RUN_A, NOON),))

    assert entry.usages == measured


def test_attribution_of_no_records_names_no_run() -> None:
    class Empty:
        def work_item_ids(self, scope):
            return ("work-1",)

        def artifact_ids(self, scope, work_item_id):
            return ("sfx:scenario-a:blueprint",)

    assert recorded_run_attributions(cast(SfxArtifactStore, Empty()), (SfxScope(TENANT, "workspace-a"),)) == {}


def bill(*lines: tuple[str, int, str], vendor: str = "vendor-m", period: MeteredPeriod = PERIOD) -> ProviderBill:
    return ProviderBill(
        bill_id="bill-1",
        vendor=vendor,
        kind="MODEL",
        period=period,
        lines=tuple(
            BillLine(subject=subject, amount=Money(amount_micros=amount, currency=currency))
            for subject, amount, currency in lines
        ),
    )


def test_a_matching_bill_agrees() -> None:
    statement = service(Sources(models=(model("m-a", RUN_A, usage()),))).statement(TENANT, PERIOD)

    assert reconcile(statement, bill(("model-x", 3000, "EUR"))).agrees


def test_every_difference_with_the_bill_is_named() -> None:
    sources = Sources(
        models=(
            model("m-a", RUN_A, usage()),
            model("m-u", RUN_A, usage("model-unpriced")),
            model("m-v", RUN_A, ModelUsage("model-x", 1, 1, "")),
        )
    )
    statement = service(sources).statement(TENANT, PERIOD)

    found = reconcile(statement, bill(("model-x", 2500, "EUR"), ("model-z", 10, "EUR")))

    assert not found.agrees
    assert {(item.code, item.subject) for item in found.differences} == {
        ("AMOUNT_DIFFERS", "model-x"),
        ("BILLED_NOT_METERED", "model-z"),
        ("METERED_COST_UNKNOWN", "model-unpriced"),
        ("VENDOR_NOT_RECORDED", "model-x"),
    }
    currency = reconcile(statement, bill(("model-x", 3000, "USD")))
    assert "CURRENCY_DIFFERS" in {item.code for item in currency.differences}
    unbilled = reconcile(statement, bill(("model-z", 10, "EUR")))
    assert ("METERED_NOT_BILLED", "model-x") in {(item.code, item.subject) for item in unbilled.differences}


def test_a_bill_of_another_period_or_with_a_repeated_line_is_refused() -> None:
    statement = service(full()).statement(TENANT, PERIOD)
    other = MeteredPeriod(start=PERIOD.start, end="2026-03-01T00:00:00.000000Z")

    with pytest.raises(MeteringRefused):
        reconcile(statement, bill(("model-x", 1, "EUR"), period=other))
    with pytest.raises(ValidationError):
        bill(("model-x", 1, "EUR"), ("model-x", 2, "EUR"))
