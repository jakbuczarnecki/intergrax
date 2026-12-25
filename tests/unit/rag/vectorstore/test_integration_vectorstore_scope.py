from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.integrations.contracts.base import IntegrationConfigurationError, LabSelectorOptIn
from intergrax.integrations.contracts.shipped_manifests import INMEMORY
from intergrax.integrations.providers.vector_store.inmemory.rag_store import (
    InMemoryVectorStore,
)
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.rag.vectorstore.bootstrap.integration_vectorstore import (
    create_default_vectorstore_manager,
    create_vectorstore_manager,
    lab_inmemory_vector_store_slug,
)
from intergrax.rag.vectorstore.contracts.native_vectorstore import (
    VectorStoreContractError,
    VectorStoreScope,
)
from intergrax.rag.vectorstore.vectorstore_manager import VectorstoreManager


def test_explicit_tenant_binds_in_memory_lab_opt_in() -> None:
    manager = create_default_vectorstore_manager(
        tenant_id="tenant-explicit",
        lab_opt_in=LabSelectorOptIn(
            selector=lab_inmemory_vector_store_slug(),
            reason="vectorstore scope unit test",
        ),
    )

    assert isinstance(manager, VectorstoreManager)
    assert manager._bound_scope == VectorStoreScope(tenant_id="tenant-explicit")


def test_typed_integration_tenant_preserves_scope_context() -> None:
    profile = IntegrationProfile(
        vector_store=INMEMORY,
        options={
            INMEMORY.slug: {
                "tenant_id": "tenant-configured",
                "namespace": " knowledge ",
                "workspace_id": " workspace-a ",
            }
        },
    )

    manager = create_vectorstore_manager(profile=profile)

    assert isinstance(manager, VectorstoreManager)
    assert manager._bound_scope == VectorStoreScope(
        tenant_id="tenant-configured",
        namespace="knowledge",
        workspace_id="workspace-a",
    )


def test_scope_tenant_and_overrides_are_canonicalized() -> None:
    profile = IntegrationProfile(
        vector_store=INMEMORY,
        options={INMEMORY.slug: {"tenant_id": " tenant-a "}},
    )

    manager = create_vectorstore_manager(
        tenant_id=" tenant-a ",
        profile=profile,
        namespace=" knowledge ",
        workspace_id=" workspace-a ",
    )

    assert manager._bound_scope == VectorStoreScope(
        tenant_id="tenant-a",
        namespace="knowledge",
        workspace_id="workspace-a",
    )


def test_explicit_and_configured_tenant_mismatch_fails_closed() -> None:
    profile = IntegrationProfile(
        vector_store=INMEMORY,
        options={INMEMORY.slug: {"tenant_id": "tenant-configured"}},
    )

    with pytest.raises(ValueError, match="tenant_id sources disagree"):
        create_vectorstore_manager(tenant_id="tenant-explicit", profile=profile)


def test_missing_tenant_does_not_create_default_scope() -> None:
    with pytest.raises(IntegrationConfigurationError, match="vector_store slug"):
        create_vectorstore_manager(profile=IntegrationProfile())


@pytest.mark.parametrize(
    "config_attribute",
    ("cfg", "store_config", "_store_config", "_config", "config"),
)
def test_config_only_provider_tenant_does_not_bind_manager(
    config_attribute: str,
) -> None:
    store = SimpleNamespace(**{config_attribute: SimpleNamespace(tenant_id="tenant-config-only")})

    with pytest.raises(ValueError, match="explicit scope or a tenant-bound provider"):
        VectorstoreManager(store)


def test_config_only_provider_accepts_explicit_scope() -> None:
    explicit_scope = VectorStoreScope(
        tenant_id="tenant-explicit",
        namespace="namespace-a",
        workspace_id="workspace-a",
    )
    store = SimpleNamespace(cfg=SimpleNamespace(tenant_id="tenant-config-only"))

    manager = VectorstoreManager(store, scope=explicit_scope)

    assert manager.bound_scope == explicit_scope


def test_provider_scope_mismatch_fails_closed() -> None:
    provider = InMemoryVectorStore(tenant_id="tenant-provider")

    with pytest.raises(ValueError, match="does not match provider tenant"):
        VectorstoreManager(
            provider,
            scope=VectorStoreScope(tenant_id="tenant-other"),
        )


def test_bound_manager_rejects_unrelated_operation_tenant() -> None:
    manager = create_vectorstore_manager(
        tenant_id="tenant-a",
        profile=IntegrationProfile(
            vector_store=INMEMORY,
            options={INMEMORY.slug: {"tenant_id": "tenant-a"}},
        ),
    )

    with pytest.raises(VectorStoreContractError, match="differs from bound scope"):
        manager.count(scope=VectorStoreScope(tenant_id="tenant-b"))
