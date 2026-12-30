# © Artur Czarnecki. All rights reserved.

"""Pure value calculation in integer minor units and basis points.

No default, no benchmark: without every required input there is no estimate, only reasons.
Money that benefits the client is rounded down; the payback period is rounded up.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal

from ..canonical import MAX_SAFE_INTEGER
from ..services.errors import SfxError
from .contracts import InputSource, SourcedNumber

MINUTES: Final = "manual_minutes_per_case"
CASES: Final = "cases_per_month"
HOURLY: Final = "cost_per_hour_minor_units"
SHARE: Final = "automated_share_bp"
RUN_COST: Final = "run_cost_per_case_minor_units"
ONE_OFF: Final = "one_off_cost_minor_units"
REQUIRED: Final = (MINUTES, CASES, HOURLY, SHARE, RUN_COST)
_WORDS: Final[Mapping[str, str]] = {
    MINUTES: "the time a person needs for one case",
    CASES: "the number of cases per month",
    HOURLY: "the cost of one hour of work",
    SHARE: "the share of cases handled without a person",
    RUN_COST: "the running cost of one case",
}

_SCALE: Final = 60 * 10_000
SAVINGS_FORMULA: Final = (
    "floor(cases_per_month * (automated_share_bp * manual_minutes_per_case * cost_per_hour_minor_units"
    " - 600000 * run_cost_per_case_minor_units) / 600000)"
)
PAYBACK_FORMULA: Final = "ceil_2dp(one_off_cost_minor_units / savings_per_month_minor_units)"
RUN_COST_FORMULA: Final = "ceil(cost_minor_units_total / executed_cases)"


@dataclass(frozen=True, slots=True)
class ValueInput:
    value: int
    unit: str
    source: InputSource
    reference: str
    #: Operands of a value derived from recorded runs; empty for a declared one.
    derived_from: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class Estimate:
    savings_per_month_minor_units: int
    payback_months: str | None
    payback_reason: str | None
    basis: Literal["ESTIMATE", "MEASURED"]


def missing_inputs(inputs: Mapping[str, ValueInput]) -> tuple[str, ...]:
    return tuple(f"{_WORDS[name]} is not declared or recorded ({name})" for name in REQUIRED if name not in inputs)


def calculate(inputs: Mapping[str, ValueInput]) -> Estimate:
    """Estimate from a complete set of inputs; refuses an incomplete one."""
    if missing_inputs(inputs):
        raise SfxError("sfx.value.incomplete", "; ".join(missing_inputs(inputs)))
    if any(item.value < 0 for item in inputs.values()) or inputs[SHARE].value > 10_000:
        raise SfxError("sfx.value.input_range", "an input is outside its range")
    savings = (
        inputs[CASES].value
        * (inputs[SHARE].value * inputs[MINUTES].value * inputs[HOURLY].value - _SCALE * inputs[RUN_COST].value)
        // _SCALE
    )
    if abs(savings) > MAX_SAFE_INTEGER:
        raise SfxError("sfx.value.overflow", "the savings exceed the safe integer range")
    payback: str | None = None
    reason: str | None = None
    if ONE_OFF not in inputs:
        reason = "no one-off cost is declared"
    elif savings <= 0:
        reason = "the inputs show no saving"
    else:
        hundredths = -(-inputs[ONE_OFF].value * 100 // savings)
        payback = f"{hundredths // 100}.{hundredths % 100:02d}"
    measured = all(item.source == "MEASURED" for item in inputs.values())
    return Estimate(savings, payback, reason, "MEASURED" if measured else "ESTIMATE")


def sourced_numbers(
    inputs: Mapping[str, ValueInput],
    estimate: Estimate,
    *,
    currency: str,
    run_sources: tuple[str, ...],
    record_sources: tuple[str, ...] = (),
) -> tuple[SourcedNumber, ...]:
    """Every input and output with its sources; the one-off amount itself is never repeated."""

    def sources_of(name: str) -> tuple[str, ...]:
        item = inputs[name]
        own = run_sources if item.derived_from else (f"{item.source}:{item.reference}",)
        return (*own, *record_sources)

    numbers = [
        SourcedNumber(
            name=name,
            value=str(item.value),
            unit=item.unit,
            formula=RUN_COST_FORMULA if item.derived_from else "declared",
            inputs=tuple(f"{key}={value}" for key, value in item.derived_from),
            sources=sources_of(name),
        )
        for name, item in sorted(inputs.items())
        if name != ONE_OFF
    ]
    used = {name: sources_of(name) for name in REQUIRED}
    numbers.append(
        SourcedNumber(
            name="savings_per_month_minor_units",
            value=str(estimate.savings_per_month_minor_units),
            unit=f"{currency} minor units per month",
            formula=SAVINGS_FORMULA,
            inputs=tuple(f"{name}={inputs[name].value}" for name in REQUIRED),
            sources=tuple(sorted({ref for refs in used.values() for ref in refs})),
        )
    )
    if estimate.payback_months is not None:
        numbers.append(
            SourcedNumber(
                name="payback_months",
                value=estimate.payback_months,
                unit="months",
                formula=PAYBACK_FORMULA,
                inputs=(
                    f"savings_per_month_minor_units={estimate.savings_per_month_minor_units}",
                    f"{ONE_OFF}: recorded in the value report",
                ),
                sources=sources_of(ONE_OFF),
            )
        )
    return tuple(numbers)
