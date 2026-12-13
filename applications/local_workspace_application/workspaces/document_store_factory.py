# © Artur Czarnecki. All rights reserved.

"""Resolve DocumentStore for LKW managed-workspace application state."""

from __future__ import annotations

import os
from typing import Literal

from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.integrations.registry.reference_document_store import (
    create_reference_in_memory_document_store,
)

from local_workspace_application.host.settings import LocalWorkspaceBackendSettings

_DEFAULT_COLLECTION = "lkw_managed_workspaces"


def resolve_lkw_runtime_document_store(
    settings: LocalWorkspaceBackendSettings | None = None,
) -> DocumentStore:
    """Resolve the canonical LKW durable store for ToolWiringContext and repositories."""
    resolved_settings = settings or LocalWorkspaceBackendSettings.from_env()
    backend = resolved_settings.document_store_backend
    if backend == "auto":
        return resolve_managed_workspace_document_store()
    return resolve_managed_workspace_document_store(backend=backend)


def _configured_backend(backend: str) -> str:
    configured_backend = (os.environ.get("LOCAL_WORKSPACE_DOCUMENT_STORE_BACKEND", backend) or "auto").strip().lower()
    if configured_backend not in {"auto", "mongodb", "inmemory"}:
        raise ValueError("local_workspace_document_store_backend_invalid")
    return configured_backend


def lkw_runtime_uses_development_in_memory_store(
    settings: LocalWorkspaceBackendSettings | None = None,
) -> bool:
    """Whether the host factory resolves the development-only in-memory backend for these settings.

    Mirrors the backend decision of ``resolve_managed_workspace_document_store`` without building a store.
    """
    resolved_settings = settings or LocalWorkspaceBackendSettings.from_env()
    configured_backend = _configured_backend(resolved_settings.document_store_backend)
    mongo_uri = (os.environ.get("INTERGRAX_MONGODB_URI") or "").strip()
    return configured_backend == "inmemory" or (configured_backend == "auto" and not mongo_uri)


def resolve_managed_workspace_document_store(
    document_store: DocumentStore | None = None,
    *,
    backend: Literal["auto", "mongodb", "inmemory"] = "auto",
) -> DocumentStore:
    """Resolve the configured store without silently downgrading production."""
    if document_store is not None:
        return document_store

    configured_backend = _configured_backend(backend)

    mongo_uri = (os.environ.get("INTERGRAX_MONGODB_URI") or "").strip()
    if configured_backend == "mongodb" or (configured_backend == "auto" and mongo_uri):
        if not mongo_uri:
            raise RuntimeError("lkw_durable_store_configuration_missing")
        from intergrax.integrations.providers.document_store.mongodb.bundle import (
            create_mongodb_document_store,
        )

        collection_name = (
            os.environ.get("LKW_MANAGED_WORKSPACE_COLLECTION", _DEFAULT_COLLECTION).strip() or _DEFAULT_COLLECTION
        )
        return create_mongodb_document_store(collection_name=collection_name).as_document_store()

    if configured_backend == "mongodb":
        raise RuntimeError("lkw_durable_store_configuration_missing")

    return create_reference_in_memory_document_store()
