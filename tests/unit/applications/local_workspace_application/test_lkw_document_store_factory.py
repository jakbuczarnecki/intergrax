# © Artur Czarnecki. All rights reserved.

"""LKW document store resolution returns a usable DocumentStore for MongoDB."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from intergrax.integrations.contracts.document_store import DocumentStore

from local_workspace_application.workspaces.document_store_factory import (
    resolve_managed_workspace_document_store,
)

pytestmark = pytest.mark.unit


def test_mongodb_backend_returns_document_store_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_WORKSPACE_DOCUMENT_STORE_BACKEND", "mongodb")
    monkeypatch.setenv("INTERGRAX_MONGODB_URI", "mongodb://lkw-unit.invalid:27017")

    with patch(
        "intergrax.integrations.providers.document_store.mongodb.opens._open_collection",
        return_value=(MagicMock(), MagicMock()),
    ):
        store = resolve_managed_workspace_document_store()

    assert isinstance(store, DocumentStore)
