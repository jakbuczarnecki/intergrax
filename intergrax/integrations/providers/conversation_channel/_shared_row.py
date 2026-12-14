# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Contribute a conversation_channel category to a catalog row owned by notification_channel.

The catalog holds one row per slug. ``slack``, ``teams``, ``discord`` and ``telegram`` are owned by
their notification_channel packages; the conversation packages only augment that row with the
``conversation_channel`` category and contract spec. The row factory dispatches on
``integration_category``; the owning notification factory never receives that keyword.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.contracts.catalog_factory import IntegrationFactory
from intergrax.integrations.registry.catalog import (
    augment_integration_contract_specs,
    registration_row,
)

if TYPE_CHECKING:
    from intergrax.integrations.registry.contract_spec import IntegrationContractSpec
    from intergrax.runtime.integrations.contracts import PlatformIntegrationContract


def _dispatching_factory(
    owning_factory: IntegrationFactory,
    conversation_factory: Callable[..., PlatformIntegrationContract],
) -> IntegrationFactory:
    def _factory(**kwargs: object) -> PlatformIntegrationContract:
        category = kwargs.pop("integration_category", None)
        if category == IntegrationCategory.CONVERSATION_CHANNEL:
            return conversation_factory(**kwargs)
        return owning_factory(**kwargs)

    return _factory


def augment_notification_row_with_conversation(
    slug: str,
    *,
    conversation_factory: Callable[..., PlatformIntegrationContract],
    contract_specs: Iterable[IntegrationContractSpec],
    register_owner: Callable[..., None],
) -> None:
    """Idempotently add ``conversation_channel`` to the notification row of ``slug``."""
    entry = registration_row(slug)
    if entry is None:
        register_owner(override=False)
        entry = registration_row(slug)
    assert entry is not None
    if IntegrationCategory.CONVERSATION_CHANNEL in entry.categories:
        return
    augment_integration_contract_specs(
        slug,
        categories=(IntegrationCategory.CONVERSATION_CHANNEL,),
        contract_specs=contract_specs,
        wrap_factory=lambda owning: _dispatching_factory(owning, conversation_factory),
    )
