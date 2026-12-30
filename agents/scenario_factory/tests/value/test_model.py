# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.tests.value.support import terms
from agents.scenario_factory.value import (
    DeclaredMoney,
    DeclaredNumber,
    DeclaredShare,
    ValueInput,
    calculate,
    missing_inputs,
    require_within_pilot_limits,
    sourced_numbers,
)


def inputs(**values: int) -> dict[str, ValueInput]:
    base = {
        "manual_minutes_per_case": 10,
        "cases_per_month": 1000,
        "cost_per_hour_minor_units": 3000,
        "automated_share_bp": 8000,
        "run_cost_per_case_minor_units": 20,
    }
    return {name: ValueInput(value, "unit", "ESTIMATED", f"ref:{name}") for name, value in (base | values).items()}


def test_savings_and_payback() -> None:
    estimate = calculate(inputs(one_off_cost_minor_units=1_000_000))
    assert estimate.savings_per_month_minor_units == 380_000
    assert estimate.payback_months == "2.64"
    assert estimate.basis == "ESTIMATE"


def test_savings_round_down_also_when_negative() -> None:
    assert (
        calculate(
            inputs(
                manual_minutes_per_case=1,
                cost_per_hour_minor_units=1,
                cases_per_month=1,
                run_cost_per_case_minor_units=0,
            )
        ).savings_per_month_minor_units
        == 0
    )
    negative = calculate(
        inputs(
            manual_minutes_per_case=1,
            cost_per_hour_minor_units=1,
            cases_per_month=1,
            run_cost_per_case_minor_units=1,
            one_off_cost_minor_units=5,
        )
    )
    assert negative.savings_per_month_minor_units == -1
    assert negative.payback_months is None and negative.payback_reason


@pytest.mark.parametrize("zero", ["cases_per_month", "automated_share_bp", "cost_per_hour_minor_units"])
def test_zero_input_shows_no_saving(zero: str) -> None:
    estimate = calculate(inputs(**{zero: 0}, one_off_cost_minor_units=100))
    assert estimate.savings_per_month_minor_units <= 0
    assert estimate.payback_months is None


def test_missing_baseline_gives_no_estimate() -> None:
    partial = inputs()
    del partial["manual_minutes_per_case"]
    assert missing_inputs(partial) == (
        "the time a person needs for one case is not declared or recorded (manual_minutes_per_case)",
    )
    with pytest.raises(SfxError, match="sfx.value.incomplete"):
        calculate(partial)


def test_negative_inputs_and_addresses_are_refused() -> None:
    with pytest.raises(ValidationError):
        DeclaredNumber(value=-1, source="ESTIMATED", reference="a")
    with pytest.raises(ValidationError):
        DeclaredShare(value=10001, source="ESTIMATED", reference="a")
    with pytest.raises(ValidationError):
        DeclaredMoney(value=1, currency="EUR", source="ESTIMATED", reference="https://host/x")


def test_every_number_is_sourced() -> None:
    given = inputs(one_off_cost_minor_units=987_654)
    numbers = sourced_numbers(given, calculate(given), currency="EUR", run_sources=())
    assert numbers and all(item.sources and item.formula for item in numbers)
    assert all("987654" not in item.model_dump_json() for item in numbers)


@pytest.mark.parametrize(
    "outside",
    [
        {"environment": "PRODUCTION"},
        {"authority_level": "L3"},
        {"data_origins": ("CLIENT",)},
        {"writes_to_client_systems": True},
        {"uses_production_credentials": True},
        {"human_submit": False},
        {"self_service": True},
        {"states_a_price": True},
    ],
)
def test_pilot_limits_refuse(outside: dict[str, object]) -> None:
    require_within_pilot_limits(terms())
    with pytest.raises(SfxError, match="sfx.value.pilot_limit"):
        require_within_pilot_limits(terms(**outside))
