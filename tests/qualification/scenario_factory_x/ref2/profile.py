# © Artur Czarnecki. All rights reserved.

"""LAB integration selection of REF-2, declared with the platform ``IntegrationProfile``."""

from __future__ import annotations

from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.contracts.integration_profile import IntegrationProfile
from intergrax.integrations.contracts.ref import normalize_integration_binding
from intergrax.integrations.contracts.shipped_manifests import SQLITE


def reference_integration_profile() -> IntegrationProfile:
    """Only the LAB store is selected. Systems A and B are stubs and have no catalog slug."""
    return IntegrationProfile(relational_store=normalize_integration_binding(SQLITE))


def profile_selection() -> dict[str, str]:
    profile = reference_integration_profile()
    category = IntegrationCategory.RELATIONAL_STORE
    return {category.value: str(profile.slug_for_category(category))}
