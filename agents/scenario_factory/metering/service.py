# © Artur Czarnecki. All rights reserved.

"""The cost statement of one tenant for a period (SFP-S11-07)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal

from intergrax.contracts.capability_metering import CapabilityUsageEvent
from intergrax.runtime.execution.budget.aggregate_accounting import ModelUsage, PriceSource

from ..execution import SandboxRunRecord
from ..persistence import SfxArtifactStore, SfxScope
from ..persistence.scope import SANDBOX_RUN_KIND
from .contracts import (
    MICROS_PER_UNIT,
    HumanRate,
    HumanTimeEntry,
    MeteredPeriod,
    Money,
    ProviderPrice,
    UsageCostStatement,
    UseLine,
    run_costs,
    scenario_costs,
    total_of,
)
from .errors import MeteringRefused
from .sources import HumanTimeSource, ModelUseEntry, ModelUseSource, ProviderUseSource, RunAttributions


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """The platform's price lookup with the one currency its rates are stated in."""

    prices: PriceSource
    currency: str


def _stamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise MeteringRefused("sfx.metering.naive_time", "a metered use has a time without a zone; state UTC")
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _micros(amount: Decimal) -> int:
    return int((amount * MICROS_PER_UNIT).to_integral_value(rounding=ROUND_CEILING))


def capability_key(event: CapabilityUsageEvent) -> str:
    identity = event.identity
    return f"{identity.source_kind.value}:{identity.source_id}:{identity.kind.value}:{identity.logical_id}"


class UsageMeteringService:
    def __init__(
        self,
        *,
        models: ModelUseSource,
        providers: ProviderUseSource,
        people: HumanTimeSource,
        attributions: RunAttributions,
        model_pricing: ModelPricing | None = None,
        provider_prices: Sequence[ProviderPrice] = (),
        human_rates: Sequence[HumanRate] = (),
    ) -> None:
        self._models = models
        self._providers = providers
        self._people = people
        self._attributions = attributions
        self._pricing = model_pricing
        self._provider_prices = {price.capability_key: price for price in provider_prices}
        self._human_rates = {rate.role: rate for rate in human_rates}
        if len(self._provider_prices) != len(provider_prices) or len(self._human_rates) != len(human_rates):
            raise MeteringRefused("sfx.metering.two_prices", "one capability or role has two prices; keep one")

    def statement(self, tenant_id: str, period: MeteredPeriod) -> UsageCostStatement:
        scenarios = self._attributions.scenarios_of_runs(tenant_id)
        found: dict[str, UseLine] = {}
        for line in self._lines(tenant_id, scenarios):
            if not period.holds(line.occurred_at):
                continue
            earlier = found.setdefault(line.use_id, line)
            if earlier != line:
                raise MeteringRefused(
                    "sfx.metering.conflicting_use", f"two different records carry the use id {line.use_id}"
                )
        uses = tuple(found[key] for key in sorted(found))
        return UsageCostStatement.sealed(
            tenant_id=tenant_id,
            period=period,
            uses=uses,
            runs=run_costs(uses),
            scenarios=scenario_costs(uses),
            tenant_total=total_of(uses),
        )

    def _lines(self, tenant_id: str, scenarios: Mapping[str, str]) -> Iterable[UseLine]:
        # A record of another tenant is not part of this statement and is not named in it.
        for entry in self._models.model_use(tenant_id):
            if entry.tenant_id == tenant_id:
                yield from self._model_lines(entry, scenarios.get(entry.run_id) if entry.run_id else None)
        for event in self._providers.provider_use(tenant_id):
            if event.tenant_id == tenant_id:
                run_id = None if event.run_id is None else str(event.run_id)
                yield self._provider_line(event, run_id, scenarios.get(run_id) if run_id else None)
        for item in self._people.human_time(tenant_id):
            if item.tenant_id == tenant_id:
                yield self._human_line(item, scenarios.get(item.run_id) if item.run_id else None)

    def _model_lines(self, entry: ModelUseEntry, scenario_id: str | None) -> Iterable[UseLine]:
        common = {
            "kind": "MODEL",
            "run_id": entry.run_id,
            "scenario_id": scenario_id,
            "occurred_at": _stamp(entry.occurred_at),
            "unit": "TOKENS",
        }
        if not entry.usages:
            yield UseLine(
                use_id=entry.use_id,
                subject="model-not-recorded",
                vendor="",
                quantity=None,
                cost=None,
                unknown_reason="no model usage is recorded for this run",
                price_ref=None,
                **common,
            )
            return
        for index, usage in enumerate(entry.usages):
            cost, price_ref, reason = self._model_cost(usage)
            yield UseLine(
                use_id=f"{entry.use_id}/{index}",
                subject=usage.model_id,
                vendor=usage.provider,
                quantity=usage.tokens,
                cost=cost,
                unknown_reason=reason,
                price_ref=price_ref,
                **common,
            )

    def _model_cost(self, usage: ModelUsage) -> tuple[Money | None, str | None, str | None]:
        price = None if self._pricing is None else self._pricing.prices.price_for(usage.model_id, usage.provider)
        if self._pricing is None or price is None:
            return None, None, f"no price of model {usage.model_id} is known; the token count is not a cost"
        amount = (
            Decimal(usage.input_tokens) * Decimal(str(price.input_per_1k))
            + Decimal(usage.output_tokens) * Decimal(str(price.output_per_1k))
        ) / 1000
        return Money(amount_micros=_micros(amount), currency=self._pricing.currency), price.price_ref, None

    def _provider_line(self, event: CapabilityUsageEvent, run_id: str | None, scenario_id: str | None) -> UseLine:
        key = capability_key(event)
        price = self._provider_prices.get(key)
        cost = (
            None
            if price is None
            else Money(
                amount_micros=price.unit_price.amount_micros * event.quantity, currency=price.unit_price.currency
            )
        )
        return UseLine(
            use_id=f"provider:{event.event_id}",
            kind="PROVIDER",
            run_id=run_id,
            scenario_id=scenario_id,
            subject=key,
            vendor=event.identity.source_id,
            occurred_at=_stamp(event.recorded_at),
            quantity=event.quantity,
            unit="CALLS",
            cost=cost,
            unknown_reason=None if cost else "no price of this provider capability is stated",
            price_ref=None if price is None else price.price_ref,
        )

    def _human_line(self, item: HumanTimeEntry, run_scenario: str | None) -> UseLine:
        if item.scenario_id and run_scenario and item.scenario_id != run_scenario:
            raise MeteringRefused(
                "sfx.metering.two_scenarios",
                f"human time {item.entry_id} states another scenario than its run; correct the entry",
            )
        rate = self._human_rates.get(item.role)
        cost = None
        if rate is not None:
            amount = Decimal(rate.hourly.amount_micros) * item.minutes / 60
            cost = Money(
                amount_micros=int(amount.to_integral_value(rounding=ROUND_CEILING)), currency=rate.hourly.currency
            )
        return UseLine(
            use_id=f"human:{item.entry_id}",
            kind="HUMAN",
            run_id=item.run_id,
            scenario_id=item.scenario_id or run_scenario,
            subject=item.role,
            vendor="",
            occurred_at=item.occurred_at,
            quantity=item.minutes,
            unit="MINUTES",
            cost=cost,
            unknown_reason=None if cost else f"no hourly rate of the role {item.role} is stated",
            price_ref=None if rate is None else rate.rate_ref,
            stated_by=item.stated_by.principal_id,
            stated_at=item.stated_at,
        )


def recorded_run_attributions(records: SfxArtifactStore, scopes: Iterable[SfxScope]) -> dict[str, str]:
    """``run_id`` to scenario of the factory's own sandbox run records in these scopes of one tenant."""
    found: dict[str, str] = {}
    for scope in scopes:
        for work_item_id in records.work_item_ids(scope):
            for artifact_id in records.artifact_ids(scope, work_item_id):
                segments = artifact_id.split(":")
                if len(segments) < 3 or segments[2] != SANDBOX_RUN_KIND:
                    continue
                run = records.get(scope, artifact_id, 1, SandboxRunRecord)
                if run is not None:
                    found[run.run.run_id] = run.scenario_id
    return found
