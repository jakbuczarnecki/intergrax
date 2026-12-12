# © Artur Czarnecki. All rights reserved.

"""Stored v1 UCA execution intents read back as v2, or fail closed."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.contracts.capability_catalog import (
    CapabilityDiscoveryIdentity,
    CapabilityKind,
    CapabilityLogicalIdentity,
    CapabilityReleaseIdentity,
    CapabilitySourceIdentity,
    CapabilitySourceKind,
)
from intergrax.contracts.capability_catalog.identity_key import CapabilityIdentityKey
from intergrax.contracts.marketplace.handoff_traceability import (
    CapabilityHandoffConsumerTarget,
)
from intergrax.contracts.tools.marketplace_qualified_capability import (
    MarketplaceQualifiedToolStage,
)
from intergrax.contracts.tools.marketplace_tool_execution_intent import (
    UcaMarketplaceToolExecutionProvenance,
)
from intergrax.contracts.tools.qualified_marketplace_tool_execution_intent import (
    QualifiedMarketplaceToolExecutionIntent,
    QualifiedMarketplaceToolExecutionIntentIntegrityError,
)
from intergrax.integrations._shared.in_memory_document_store import (
    InMemoryDocumentStore,
)
from intergrax.integrations.contracts.document_store import DocumentRecord
from intergrax.tools.marketplace_qualified_capability_staging import (
    DocumentStoreMarketplaceQualifiedToolStageRepository,
)
from intergrax.tools.qualified_marketplace_tool_execution_intent_repository import (
    DocumentStoreQualifiedMarketplaceToolExecutionIntentRepository,
)

pytestmark = pytest.mark.unit

_SUBJECT = "qualified-capability-subject:q:domain_handoff_reference:h"
_DISCOVERY = CapabilityDiscoveryIdentity(
    kind=CapabilityKind.TOOL,
    source=CapabilitySourceIdentity(
        source_id="official.tools.v1",
        source_kind=CapabilitySourceKind.OFFICIAL,
    ),
    logical=CapabilityLogicalIdentity(kind=CapabilityKind.TOOL, logical_id="tools.v1"),
)


def _store_with_v1_intent() -> InMemoryDocumentStore:
    legacy = QualifiedMarketplaceToolExecutionIntent(
        execution_request_id="exec-req-1",
        binding_operation_id="bind-1",
        resume_operation_id="resume-1",
        tenant_id="tenant-a",
        task_id="task_00000000000000000000000000000001",
        worker_need_id="worker-need-1",
        qualified_subject_reference=_SUBJECT,
        handoff_id="handoff-1",
        selected_operation="invoke",
    )
    store = InMemoryDocumentStore()
    store.put(
        DocumentRecord(
            partition_key="intergrax.qualified_marketplace_tool_execution_intent.v1",
            row_key="exec-req-1",
            data={
                "schema_version": ("intergrax.qualified_marketplace_tool_execution_intent.persistence.v1"),
                "intent": legacy.model_dump(mode="json"),
            },
        ),
    )
    return store


def _stage(*, tenant_id: str) -> MarketplaceQualifiedToolStage:
    return MarketplaceQualifiedToolStage(
        handoff_id="handoff-1",
        tenant_id=tenant_id,
        selected_release=CapabilityReleaseIdentity(
            discovery=_DISCOVERY,
            publisher="publisher",
            version_label="1.0.0",
            content_digest="sha256:abc",
            package_reference="pkg://v1",
        ),
        discovery_correlation_id="discovery-1",
        selection_id="selection-1",
        consumer_target=CapabilityHandoffConsumerTarget.TOOL_DOMAIN,
        downstream_consumer_id="tool.qualification_staging.v1",
        recorded_at=datetime(2026, 3, 26, 12, 0, tzinfo=UTC),
    )


def test_v1_intent_projects_to_v2_from_the_staged_release() -> None:
    store = _store_with_v1_intent()
    stages = DocumentStoreMarketplaceQualifiedToolStageRepository(store)
    stages.stage(_stage(tenant_id="tenant-a"))

    loaded = DocumentStoreQualifiedMarketplaceToolExecutionIntentRepository(
        store,
        stage_repository=stages,
    ).get(execution_request_id="exec-req-1")

    assert loaded is not None
    assert loaded.capability_identity == CapabilityIdentityKey.from_discovery_identity(
        _DISCOVERY,
    )
    assert loaded.subject_reference == _SUBJECT
    assert loaded.selected_operation == "invoke"
    assert loaded.provenance == UcaMarketplaceToolExecutionProvenance(
        handoff_id="handoff-1",
        resume_operation_id="resume-1",
        uca_qualified_subject_reference=_SUBJECT,
    )


def test_v1_intent_without_stage_repository_fails_closed() -> None:
    repo = DocumentStoreQualifiedMarketplaceToolExecutionIntentRepository(
        _store_with_v1_intent(),
    )
    with pytest.raises(QualifiedMarketplaceToolExecutionIntentIntegrityError):
        repo.get(execution_request_id="exec-req-1")


def test_v1_intent_staged_only_for_another_tenant_fails_closed() -> None:
    store = _store_with_v1_intent()
    stages = DocumentStoreMarketplaceQualifiedToolStageRepository(store)
    stages.stage(_stage(tenant_id="tenant-b"))
    repo = DocumentStoreQualifiedMarketplaceToolExecutionIntentRepository(
        store,
        stage_repository=stages,
    )
    with pytest.raises(QualifiedMarketplaceToolExecutionIntentIntegrityError):
        repo.get(execution_request_id="exec-req-1")
