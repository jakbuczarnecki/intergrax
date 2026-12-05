# © Artur Czarnecki. All rights reserved.

"""Real qualification runs for the built-in durable SQLite memory providers (T-IGX-125-A).

PRODUCT/STRICT admission never trusts provider-declared qualification or durability. This
module executes the canonical behavioral suite and restart-reopen proofs against fresh
SQLite files and maps the outcomes into platform-owned evidence registries. A failed proof
yields NOT_QUALIFIED / NOT_DURABLE evidence, so admission stays fail-closed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from intergrax.applications._shared.memory_provider_admission import (
    _BUILTIN_SQLITE_ORGANIZATION_PROFILE_STORE_ID,
    _BUILTIN_SQLITE_SESSION_STORAGE_ID,
)
from intergrax.llm.messages import ChatMessage
from intergrax.memory.contracts.provider_admission_evidence import (
    MemoryProviderAdmissionEvidenceContext,
)
from intergrax.memory.contracts.provider_durability_evidence import (
    MemoryProviderDurabilityEvidence,
    MemoryProviderDurabilityProofKind,
    MemoryProviderTrustedDurabilityStatus,
    durability_evidence_from_reopen_proof,
)
from intergrax.memory.contracts.provider_identity import BUILTIN_SQLITE_USER_PROFILE_ID
from intergrax.memory.contracts.provider_qualification import (
    MemoryProviderCapabilityKind,
    MemoryProviderDescriptor,
    MemoryProviderQualificationContext,
)
from intergrax.memory.provider_qualification.bindings import MemoryProviderCapabilityFactories
from intergrax.memory.provider_qualification.durable_user_profile import (
    DurabilityQualificationMode,
    run_durable_user_profile_production_qualification,
    user_profile_qualification_request,
)
from intergrax.memory.provider_qualification.factory import MemoryProviderInstanceFactory
from intergrax.memory.provider_qualification.in_memory_durability_evidence_registry import (
    InMemoryMemoryProviderDurabilityEvidenceRegistry,
)
from intergrax.memory.provider_qualification.user_profile_admission_evidence import (
    build_user_profile_admission_evidence_from_durable_qualification,
)
from intergrax.memory.stores.sqlite_user_profile_store import SQLiteUserProfileStore
from intergrax.runtime.nexus.session.sqlite_session_storage import SQLiteSessionStorage
from intergrax.runtime.organization.stores.sqlite_organization_profile_store import (
    SQLiteOrganizationProfileStore,
)
from intergrax.runtime.persistence.sqlite_composition import create_sqlite_session_storage

__all__ = [
    "BuiltinSqliteMemoryQualification",
    "qualify_builtin_sqlite_memory_providers",
]

_EVIDENCE_SOURCE = "builtin_sqlite_memory_qualification"
_QUAL_TENANT = "builtin-sqlite-qual-tenant"


@dataclass(frozen=True, slots=True)
class BuiltinSqliteMemoryQualification:
    """Outcome of one qualification run over the built-in SQLite memory providers."""

    qualification_run_id: str
    admission_evidence: MemoryProviderAdmissionEvidenceContext
    user_profile_production_durable_qualified: bool
    session_storage_reopen_passed: bool
    session_storage_update_reopen_passed: bool
    organization_profile_reopen_passed: bool
    organization_profile_delete_reopen_passed: bool

    @property
    def all_passed(self) -> bool:
        return (
            self.user_profile_production_durable_qualified
            and self.session_storage_reopen_passed
            and self.session_storage_update_reopen_passed
            and self.organization_profile_reopen_passed
            and self.organization_profile_delete_reopen_passed
        )


class _SqliteUserProfileFactory(MemoryProviderInstanceFactory[SQLiteUserProfileStore]):
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    async def create(self) -> SQLiteUserProfileStore:
        return SQLiteUserProfileStore(str(self._db_path))

    async def dispose(self, instance: SQLiteUserProfileStore) -> None:
        instance.close()


def _close_session_storage(storage: SQLiteSessionStorage) -> None:
    storage._connection.close()  # noqa: SLF001 — store exposes no close(); release file for reopen


async def _prove_sqlite_session_storage_restart_reopen(
    data_dir: Path,
    *,
    run_id: str,
) -> tuple[bool, bool]:
    """RESTART_REOPEN proofs on the same SQLite layout product wiring uses.

    Returns ``(reopen_passed, update_reopen_passed)``: a created session with one message
    survives reopen, and a later metadata update survives a second reopen. The session storage
    contract has no delete operation, so update durability is the mutation proof.
    """
    marker = f"session-reopen-{run_id}"
    update_marker = f"session-update-{run_id}"
    first = create_sqlite_session_storage(data_dir=data_dir)
    try:
        session = await first.create_session(
            tenant_id=_QUAL_TENANT,
            workspace_id="builtin-sqlite-qual-workspace",
            user_id="builtin-sqlite-qual-user",
            metadata={"qualification_run_id": run_id},
        )
        await first.append_message(
            tenant_id=_QUAL_TENANT,
            session_id=session.id,
            message=ChatMessage(role="user", content=marker),
        )
    finally:
        _close_session_storage(first)

    second = create_sqlite_session_storage(data_dir=data_dir)
    try:
        restored = await second.get_session(tenant_id=_QUAL_TENANT, session_id=session.id)
        if restored is None or restored.metadata.get("qualification_run_id") != run_id:
            return False, False
        history = await second.get_history(
            tenant_id=_QUAL_TENANT,
            session_id=session.id,
            native_tools=True,
        )
        if len(history) != 1 or history[0].content != marker:
            return False, False
        restored.metadata = {**restored.metadata, "update_marker": update_marker}
        await second.save_session(restored)
    finally:
        _close_session_storage(second)

    third = create_sqlite_session_storage(data_dir=data_dir)
    try:
        updated = await third.get_session(tenant_id=_QUAL_TENANT, session_id=session.id)
        return True, updated is not None and updated.metadata.get("update_marker") == update_marker
    finally:
        _close_session_storage(third)


async def _prove_sqlite_organization_profile_restart_reopen(
    db_path: Path,
    *,
    run_id: str,
) -> tuple[bool, bool]:
    """Returns ``(reopen_passed, delete_reopen_passed)`` for the SQLite organization store."""
    organization_id = "builtin-sqlite-qual-org"
    marker = f"org-reopen-{run_id}"
    first = SQLiteOrganizationProfileStore(str(db_path))
    try:
        profile = await first.get_profile(organization_id)
        profile.system_instructions = marker
        await first.save_profile(profile)
    finally:
        first.close()

    second = SQLiteOrganizationProfileStore(str(db_path))
    try:
        restored = await second.get_profile(organization_id)
        if restored.system_instructions != marker:
            return False, False
        await second.delete_profile(organization_id)
    finally:
        second.close()

    third = SQLiteOrganizationProfileStore(str(db_path))
    try:
        after_delete = await third.get_profile(organization_id)
        return True, after_delete.system_instructions != marker
    finally:
        third.close()


async def qualify_builtin_sqlite_memory_providers(
    work_dir: Path,
    *,
    qualification_run_id: str,
    reference_time_iso: str,
) -> BuiltinSqliteMemoryQualification:
    """Qualify ``sqlite.user_profile``, ``sqlite.session_storage`` and ``sqlite.organization_profile``.

    ``work_dir`` must be an empty, caller-owned directory; every proof uses its own file.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    user_db = work_dir / "user_profile.db"
    context = MemoryProviderQualificationContext(
        qualification_run_id=qualification_run_id,
        tenant_qualification_id=_QUAL_TENANT,
        user_qualification_id="builtin-sqlite-qual-user",
        workspace_qualification_id="builtin-sqlite-qual-workspace",
        reference_time_iso=reference_time_iso,
    )

    def _create_store() -> SQLiteUserProfileStore:
        return SQLiteUserProfileStore(str(user_db))

    async def _dispose_store(store: SQLiteUserProfileStore) -> None:
        store.close()

    user_profile = await run_durable_user_profile_production_qualification(
        descriptor=MemoryProviderDescriptor(
            provider_id=BUILTIN_SQLITE_USER_PROFILE_ID,
            capabilities=(MemoryProviderCapabilityKind.USER_PROFILE_STORE,),
        ),
        context=context,
        request=user_profile_qualification_request(),
        factories=MemoryProviderCapabilityFactories(
            user_profile_store=_SqliteUserProfileFactory(user_db),
        ),
        create_store=_create_store,
        dispose_store=_dispose_store,
        durability_mode=DurabilityQualificationMode.DURABLE_PERSISTENCE,
    )
    bundle = build_user_profile_admission_evidence_from_durable_qualification(
        canonical=user_profile.canonical,
        reopen_passed=user_profile.reopen_passed,
        delete_reopen_passed=user_profile.delete_reopen_passed,
        production_durable_qualified=user_profile.production_durable_qualified,
        durability_evidence_source=_EVIDENCE_SOURCE,
    )

    session_reopen, session_update_reopen = await _prove_sqlite_session_storage_restart_reopen(
        work_dir / "session_storage",
        run_id=qualification_run_id,
    )
    org_reopen, org_delete_reopen = await _prove_sqlite_organization_profile_restart_reopen(
        work_dir / "organization_profile.db",
        run_id=qualification_run_id,
    )

    durability_registry = bundle.admission_evidence.durability_registry
    if not isinstance(durability_registry, InMemoryMemoryProviderDurabilityEvidenceRegistry):
        raise TypeError("durable qualification bundle must use the in-memory durability registry")
    # Admission resolves both stores with SESSION_STORAGE capability identities.
    durability_registry.register(
        MemoryProviderDurabilityEvidence(
            provider_id=_BUILTIN_SQLITE_SESSION_STORAGE_ID,
            capability=MemoryProviderCapabilityKind.SESSION_STORAGE,
            durability_status=(
                MemoryProviderTrustedDurabilityStatus.DURABLE
                if session_reopen and session_update_reopen
                else MemoryProviderTrustedDurabilityStatus.NOT_DURABLE
            ),
            qualification_run_id=qualification_run_id,
            reference_time_iso=reference_time_iso,
            evidence_source=_EVIDENCE_SOURCE,
            proof_kind=MemoryProviderDurabilityProofKind.RESTART_REOPEN,
        ),
    )
    durability_registry.register(
        durability_evidence_from_reopen_proof(
            provider_id=_BUILTIN_SQLITE_ORGANIZATION_PROFILE_STORE_ID,
            capability=MemoryProviderCapabilityKind.SESSION_STORAGE,
            qualification_run_id=qualification_run_id,
            reference_time_iso=reference_time_iso,
            reopen_passed=org_reopen,
            delete_reopen_passed=org_delete_reopen,
            evidence_source=_EVIDENCE_SOURCE,
        ),
    )

    return BuiltinSqliteMemoryQualification(
        qualification_run_id=qualification_run_id,
        admission_evidence=bundle.admission_evidence,
        user_profile_production_durable_qualified=user_profile.production_durable_qualified,
        session_storage_reopen_passed=session_reopen,
        session_storage_update_reopen_passed=session_update_reopen,
        organization_profile_reopen_passed=org_reopen,
        organization_profile_delete_reopen_passed=org_delete_reopen,
    )
