# © Artur Czarnecki. All rights reserved.

"""Test fixture: a clearly fictitious price source for the arm cost bound (never a real price)."""

from __future__ import annotations

from intergrax.runtime.adaptive.agent_design_search.search_envelope import AdasPriceCostBound
from intergrax.runtime.execution.budget.aggregate_accounting import ModelPrice, StaticPriceSource

TEST_MODEL = "test-model-not-a-real-price"
TEST_PRICE = ModelPrice("test-fixture-price", 0.0001, 0.0001)


def fixture_cost_bound(per_1k: float | None = None) -> AdasPriceCostBound:
    price = TEST_PRICE if per_1k is None else ModelPrice("test-fixture-price", per_1k, per_1k)
    return AdasPriceCostBound(StaticPriceSource({TEST_MODEL: price}), (("", TEST_MODEL),))
