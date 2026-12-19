# © Artur Czarnecki. All rights reserved.

"""Wiring must hand consumers the ``DocumentStore``, not the vendor integration entrypoint (KR-07)."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.integration_tool_wiring import wire_integration_tool_context
from intergrax.integrations._shared.conformance import assert_conditional_document_store
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.providers.document_store.mongodb.integration import (
    MongoDBDocumentStoreIntegration,
)
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.tools.registry.wiring import ToolWiringContext

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _profile_and_store() -> tuple[IntegrationProfile, InMemoryDocumentStore]:
    store = InMemoryDocumentStore()
    integration = MongoDBDocumentStoreIntegration.from_client(store)
    return IntegrationProfile(document_store=integration), store


def test_from_integration_profile_exposes_conditional_document_store() -> None:
    profile, store = _profile_and_store()
    context = ToolWiringContext.from_integration_profile(profile)
    assert assert_conditional_document_store(context.document_store) is store


def test_extended_wiring_exposes_conditional_document_store() -> None:
    profile, store = _profile_and_store()
    context = wire_integration_tool_context(ToolWiringContext(), profile)
    assert assert_conditional_document_store(context.document_store) is store
