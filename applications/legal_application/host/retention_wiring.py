# © Artur Czarnecki. All rights reserved.

"""Artifact retention inputs of the Legal queue worker (EX-D8-01)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from intergrax.contracts.persistence_topology import PersistenceTopology
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.runtime.agent_governance.audit import GovernanceAuditRecorder
from intergrax.runtime.agent_governance.document_store_audit_sink import DocumentStoreGovernanceAuditSink
from intergrax.runtime.execution.agent_runtime_context import ArtifactStore
from intergrax.runtime.persistence.sqlite_opens import open_artifact_store_at

from legal_application.host.settings import LegalBackendSettings

_TENANTS_ENV = "LEGAL_ARTIFACT_RETENTION_TENANT_IDS"
_STORE_ENV = "LEGAL_ARTIFACT_STORE_SQLITE_PATH"


class LegalRetentionConfigurationError(ValueError):
    """The configured retention inputs do not match the composed queue worker."""


@dataclass(frozen=True, slots=True)
class LegalRetentionWiring:
    artifact_store: ArtifactStore
    audit: GovernanceAuditRecorder
    tenant_ids: tuple[str, ...]


def resolve_legal_retention_wiring(
    settings: LegalBackendSettings,
    *,
    production_mode: bool,
    required_topology: PersistenceTopology,
    document_store: DocumentStore | None,
) -> LegalRetentionWiring | None:
    """Retention is required exactly for the STRICT queue worker; there is no default tenant or path.

    Returns ``None`` when no retention applies. Raises when retention is required but not
    configured, or configured where no sweep can run.
    """
    tenant_ids = tuple(settings.artifact_retention_tenant_ids)
    store_path = (settings.artifact_store_sqlite_path or "").strip()
    if not (settings.include_queue_worker and production_mode):
        if tenant_ids or store_path:
            raise LegalRetentionConfigurationError(
                f"{_TENANTS_ENV} / {_STORE_ENV} need the STRICT queue worker "
                "(LEGAL_INCLUDE_QUEUE_WORKER=true); no retention sweep would run here"
            )
        return None
    missing = [name for name, value in ((_TENANTS_ENV, tenant_ids), (_STORE_ENV, store_path)) if not value]
    if missing:
        raise LegalRetentionConfigurationError(
            "the STRICT Legal queue worker requires artifact retention; set " + ", ".join(missing)
        )
    if required_topology is PersistenceTopology.SHARED_MULTI_HOST:
        raise LegalRetentionConfigurationError(
            "the SQLite artifact store is single-host and cannot satisfy a SHARED_MULTI_HOST Legal environment"
        )
    if document_store is None:
        raise LegalRetentionConfigurationError("artifact retention requires a document store for its audit trail")
    return LegalRetentionWiring(
        artifact_store=open_artifact_store_at(Path(store_path)),
        audit=GovernanceAuditRecorder(DocumentStoreGovernanceAuditSink(document_store)),
        tenant_ids=tenant_ids,
    )
