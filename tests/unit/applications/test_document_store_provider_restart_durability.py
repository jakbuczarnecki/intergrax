# © Artur Czarnecki. All rights reserved.

"""Document store providers declare process-restart durability honestly (AFS-W2-03-P12).

No live services: concrete adapters are built over stub clients; only the declared capability
and the production guard's reaction to it are asserted.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from intergrax.applications._shared.profile_resolution.wiring import (
    resolve_effective_profile_persistence_wiring,
)
from intergrax.applications.contracts.profile_resolution.errors import EffectiveProfileRevisionError
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import ConditionalDocumentStore
from intergrax.integrations.contracts.document_store_process_durability import (
    document_store_survives_process_restart,
)
from intergrax.integrations.providers.document_store.cassandra.adapter import _CassandraDocumentStore
from intergrax.integrations.providers.document_store.cassandra.bundle import resolve_cassandra_config
from intergrax.integrations.providers.document_store.mongodb.adapter import _MongoDBDocumentStore
from intergrax.integrations.providers.document_store.mongodb.bundle import resolve_mongodb_config

pytestmark = pytest.mark.unit


def _mongo_store() -> Any:
    config = resolve_mongodb_config(uri="mongodb://stub.invalid:27017", database="d", collection_name="c")
    return _MongoDBDocumentStore(SimpleNamespace(config=config))  # type: ignore[arg-type]


def _cassandra_store() -> Any:
    config = resolve_cassandra_config(contact_points="stub.invalid", keyspace="d", table="c")
    return _CassandraDocumentStore(SimpleNamespace(config=config))  # type: ignore[arg-type]


def test_in_memory_store_does_not_declare_durability() -> None:
    assert document_store_survives_process_restart(InMemoryDocumentStore()) is False


@pytest.mark.parametrize("factory", [_mongo_store, _cassandra_store])
def test_server_backed_providers_declare_durability(factory: Any) -> None:
    store = factory()
    assert isinstance(store, ConditionalDocumentStore)
    assert document_store_survives_process_restart(store) is True


def test_postgresql_declares_durability() -> None:
    from intergrax.integrations.providers.document_store.postgresql.adapter import _PostgreSQLDocumentStore

    assert _PostgreSQLDocumentStore.survives_process_restart.fget is not None  # type: ignore[attr-defined]


def test_mongodb_integration_forwards_the_concrete_store() -> None:
    from intergrax.integrations.providers.document_store.mongodb.integration import (
        MongoDBDocumentStoreIntegration,
    )

    store = _mongo_store()
    integration = MongoDBDocumentStoreIntegration.from_client(store)
    assert integration.as_document_store() is store
    assert document_store_survives_process_restart(integration.as_document_store()) is True


def test_production_composition_accepts_mongodb_backed_store_and_refuses_in_memory() -> None:
    wiring = resolve_effective_profile_persistence_wiring(production_mode=True, document_store=_mongo_store())
    assert wiring.revision_store.is_durable is True
    assert wiring.pinning_store.is_durable is True
    with pytest.raises(EffectiveProfileRevisionError):
        resolve_effective_profile_persistence_wiring(production_mode=True, document_store=InMemoryDocumentStore())
