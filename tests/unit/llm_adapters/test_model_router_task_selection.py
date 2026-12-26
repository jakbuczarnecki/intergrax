# © Artur Czarnecki. All rights reserved.

"""IIS-W5-06 — task-appropriate selection among permitted, qualified profiles."""

from __future__ import annotations

import pytest
from intergrax.llm_adapters.contracts.llm_profile import LLMProfile
from intergrax.llm_adapters.registry.model_router import ModelRouter

pytestmark = pytest.mark.unit

_LARGE = LLMProfile(provider="alpha", model="large")
_SMALL = LLMProfile(provider="beta", model="small")
_ALL = (_LARGE, _SMALL)
_QUALITY = {"alpha:large": 0.9, "beta:small": 0.6}
_COST = {"alpha:large": 10.0, "beta:small": 1.0}
_FLOORS = {"simple": 0.5, "complex": 0.8}


def _router(hint: str | None = None) -> ModelRouter:
    return ModelRouter(primary=_LARGE, fallbacks=(_SMALL,), policy_route_hint=hint)


def _select(router: ModelRouter, **overrides: object):
    arguments: dict[str, object] = {
        "permitted_profiles": _ALL,
        "declared_quality": _QUALITY,
        "declared_cost": _COST,
        "cost_basis": "table-1",
        "quality_floors": _FLOORS,
    }
    arguments.update(overrides)
    return router.select_for_task(**arguments)


def test_simple_task_takes_cheapest_qualified_profile_and_records_cost_basis() -> None:
    chain, decision = _select(_router(), task_complexity="simple")

    assert chain == (_SMALL, _LARGE)
    assert decision.profile_id == "beta:small"
    assert decision.routing_reason == "lowest_declared_cost"
    assert decision.cost_basis == "table-1"


def test_complex_task_has_no_fallback_below_the_required_quality() -> None:
    chain, decision = _select(_router(), task_complexity="complex")

    assert chain == (_LARGE,)
    assert decision.fallback_profile_id is None
    rejected = [item for item in decision.candidates if item["eligibility"] == "rejected"]
    assert [(item["profile_id"], item["reason"]) for item in rejected] == [("beta:small", "below_required_quality")]


def test_fallback_is_never_widened_past_the_permitted_set() -> None:
    chain, decision = _select(_router(), permitted_profiles=(_LARGE,), availability={"alpha:large": False})

    assert chain == ()
    assert decision.profile_id == ""
    assert decision.routing_reason == "no_eligible_profile"


def test_unknown_price_and_quality_are_explicit() -> None:
    _, decision = _select(_router(), declared_quality={}, declared_cost={}, cost_basis=None)

    assert decision.routing_reason == "declared_order_cost_unknown"
    assert decision.cost_basis == "unknown"
    assert decision.candidates[0]["declared_cost"] == "unknown"
    assert decision.candidates[0]["declared_quality"] == "unknown"
    assert decision.candidates[0]["availability"] == "unknown"


def test_complexity_without_a_declared_floor_fails_closed() -> None:
    chain, decision = _select(_router(), task_complexity="novel")

    assert chain == ()
    assert {item["reason"] for item in decision.candidates} == {"no_quality_floor_for_complexity"}


def test_quality_hint_ranks_quality_before_cost() -> None:
    chain, decision = _select(_router("quality"))

    assert chain == (_LARGE, _SMALL)
    assert decision.routing_reason == "highest_declared_quality"


def test_deterministic_path_needs_no_model() -> None:
    chain, decision = _select(_router(), requires_model=False, availability={"alpha:large": False})

    assert chain == ()
    assert decision.routing_reason == "no_model_required"
    assert decision.candidates == ()
