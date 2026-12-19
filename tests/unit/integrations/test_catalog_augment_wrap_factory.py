# © Artur Czarnecki. All rights reserved.

"""``augment_integration_contract_specs(wrap_factory=...)`` dispatches through the owner row."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from intergrax.integrations.contracts.base import IntegrationCategory, IntegrationEntry
from intergrax.integrations.registry.bootstrap import (
    register_default_integrations,
    reset_default_integrations_state,
)
from intergrax.integrations.registry.catalog import (
    augment_integration_contract_specs,
    clear_catalog,
    get_entry,
    register_integration,
)
from intergrax.runtime.integrations.categories.embedding import EmbeddingProviderIntegrationContract

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _isolated_catalog() -> Iterator[None]:
    clear_catalog()
    reset_default_integrations_state()
    yield
    clear_catalog()
    reset_default_integrations_state()


@pytest.mark.parametrize("slug", ["openai", "ollama"])
def test_embedding_category_is_built_through_the_owner_row(slug: str) -> None:
    register_default_integrations(preset="full")

    built = get_entry(slug).factory(
        integration_category=IntegrationCategory.EMBEDDING_PROVIDER,
        enabled=False,
    )

    assert isinstance(built, EmbeddingProviderIntegrationContract)


def test_wrap_factory_wraps_the_owning_factory_once_and_keeps_one_row() -> None:
    owner_calls: list[dict[str, object]] = []

    def _owner(**kwargs: object) -> object:
        owner_calls.append(kwargs)
        return "owner"

    def _wrap(owning_factory):
        def _factory(**kwargs: object) -> object:
            if kwargs.get("integration_category") == IntegrationCategory.EMBEDDING_PROVIDER:
                return "embedding"
            return owning_factory(**kwargs)

        return _factory

    register_integration(
        IntegrationEntry(slug="wrap_probe", categories=(), factory=_owner),
    )

    augment_integration_contract_specs("wrap_probe", contract_specs=(), wrap_factory=_wrap)

    factory = get_entry("wrap_probe").factory
    assert factory(integration_category=IntegrationCategory.EMBEDDING_PROVIDER) == "embedding"
    assert factory(enabled=True) == "owner"
    assert owner_calls == [{"enabled": True}]


def test_augment_without_wrap_factory_keeps_the_owning_factory() -> None:
    def _owner(**_: object) -> object:
        return "owner"

    register_integration(
        IntegrationEntry(slug="wrap_probe", categories=(), factory=_owner),
    )

    augment_integration_contract_specs("wrap_probe", contract_specs=())

    assert get_entry("wrap_probe").factory is _owner
