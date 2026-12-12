# © Artur Czarnecki. All rights reserved.

"""Governance audit sink on the platform document store (survives a process restart with that store)."""

from __future__ import annotations

from intergrax.contracts.agent_runtime_governance import GovernanceAuditEvent
from intergrax.integrations.contracts.document_store import DocumentRecord, DocumentStore

GOVERNANCE_AUDIT_PARTITION_PREFIX = "intergrax.governance_audit.v1"


class DocumentStoreGovernanceAuditSink:
    """Writes one document per audit event, partitioned by tenant. A failed write propagates."""

    def __init__(self, document_store: DocumentStore) -> None:
        self._document_store = document_store

    def record(self, event: GovernanceAuditEvent) -> None:
        self._document_store.put(
            DocumentRecord(
                partition_key=f"{GOVERNANCE_AUDIT_PARTITION_PREFIX}:{event.tenant_id}",
                row_key=event.event_id,
                data=event.model_dump(mode="json"),
            )
        )
