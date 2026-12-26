# © Artur Czarnecki. All rights reserved.

"""IIS-W5-06 wiring — declared quality floors select the failover chain; no declaration changes nothing."""

from __future__ import annotations

import pytest
from intergrax.llm_adapters.contracts.llm_profile import LLMProfile
from intergrax.llm_adapters.contracts.llm_provider import LLMProvider
from intergrax.runtime.execution.budget.aggregate_accounting import ModelPrice, StaticPriceSource
from intergrax.runtime.wiring.llm_resolver import select_qualified_profiles
from pydantic import ValidationError

pytestmark = pytest.mark.unit

_PRICES = StaticPriceSource(
    {
        "cheap": ModelPrice(price_ref="t", input_per_1k=1.0, output_per_1k=1.0),
        "dear": ModelPrice(price_ref="t", input_per_1k=5.0, output_per_1k=5.0),
    }
)


def _profile(model: str, quality: float | None) -> LLMProfile:
    return LLMProfile(provider=LLMProvider.OLLAMA, model=model, declared_quality=quality)


def _primary(*fallbacks: LLMProfile) -> LLMProfile:
    return LLMProfile(
        provider=LLMProvider.OLLAMA,
        model="dear",
        declared_quality=0.9,
        quality_floors={"plan": 0.8},
        fallback_profiles=fallbacks,
    )


def test_chain_holds_only_qualified_profiles_cheapest_first() -> None:
    profile = _primary(_profile("cheap", 0.85), _profile("unrated", None))

    chain, decision = select_qualified_profiles(profile, hint=None, task_class="plan", price_source=_PRICES)

    assert [item.model for item in chain] == ["cheap", "dear"]
    assert decision.required_quality == 0.8
    assert decision.candidates


def test_no_qualified_profile_yields_an_empty_chain() -> None:
    profile = _primary().model_copy(update={"quality_floors": {"plan": 0.95}})

    chain, decision = select_qualified_profiles(profile, hint=None, task_class="plan", price_source=_PRICES)

    assert chain == ()
    assert decision.routing_reason


def test_profile_without_declaration_serializes_as_before() -> None:
    dumped = LLMProfile(provider=LLMProvider.OLLAMA, model="m").model_dump()

    assert "declared_quality" not in dumped
    assert "quality_floors" not in dumped


@pytest.mark.parametrize("value", [-1.0, float("nan")])
def test_declared_quality_must_be_finite_and_non_negative(value: float) -> None:
    with pytest.raises(ValidationError):
        _profile("m", value)
