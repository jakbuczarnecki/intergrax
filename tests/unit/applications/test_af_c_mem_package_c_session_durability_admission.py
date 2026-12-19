# © Artur Czarnecki. All rights reserved.

"""ARCH-FREEZE package C: session/org durability evidence and episodic composition admission."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared.memory_provider_admission import (
    MemoryOrgSessionAdmissionError,
    MemoryOrgSessionAdmissionReason,
    _durability_evidence_identity_matches,
    validate_episodic_recall_composition_admission,
    validate_organization_and_session_admission,
)
from intergrax.applications._shared.memory_wiring import (
    build_session_manager_from_environment,
    resolve_memory_platform_wiring,
)
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    MemoryProfile,
)
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.contracts.persistence_topology import DeploymentTopology, PersistenceTopology
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.memory.contracts.provider_durability_evidence import (
    MemoryProviderDurabilityEvidence,
    MemoryProviderDurabilityEvidenceLookup,
    MemoryProviderDurabilityEvidenceResolveStatus,
    MemoryProviderDurabilityProofKind,
    MemoryProviderTrustedDurabilityStatus,
)
from intergrax.memory.contracts.provider_identity import (
    MemoryProviderIdentity,
    MemoryProviderIdentitySource,
)
from intergrax.memory.contracts.provider_qualification import (
    MemoryProviderCapabilityKind,
    MemoryProviderQualificationStatus,
)
from intergrax.memory.contracts.provider_qualification_evidence import (
    MemoryProviderQualificationEvidence,
)
from intergrax.memory.provider_qualification import InMemoryMemoryProviderDurabilityEvidenceRegistry
from intergrax.memory.provider_qualification.in_memory_evidence_registry import (
    InMemoryMemoryProviderQualificationEvidenceRegistry,
)
from intergrax.runtime.nexus.session.document_store_session_storage import DocumentStoreSessionStorage
from intergrax.runtime.nexus.session.in_memory_session_storage import InMemorySessionStorage

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _strict_product(memory: MemoryProfile) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.product_defaults(profile_id="af.c.mem")
    env.integration_profile = IntegrationProfile()
    env.execution_mode = ExecutionMode.STRICT
    env.memory_profile = memory
    return env


def _org_only_sqlite_env(
    *,
    deployment: DeploymentTopology,
    tmp_path: Path,
) -> ApplicationEnvironmentProfile:
    env = _strict_product(MemoryProfile(enable_org_memory=True))
    env.meta = env.meta.model_copy(update={"deployment_topology": deployment})
    env.integration_profile = IntegrationProfile.lab_harness_preset()
    env.integration_profile.options = {
        **(env.integration_profile.options or {}),
        "sqlite": {"data_dir": str(tmp_path)},
    }
    return env


class _FoundMismatchedVersionDurabilityRegistry:
    """Test-only registry that returns FOUND without honoring the requested version."""

    def __init__(self, evidence: MemoryProviderDurabilityEvidence) -> None:
        self._evidence = evidence

    def resolve(
        self,
        provider_id: str,
        capability: MemoryProviderCapabilityKind,
        provider_version: str | None = None,
        backing_provider_id: str | None = None,
        backing_provider_version: str | None = None,
    ) -> MemoryProviderDurabilityEvidenceLookup:
        _ = (provider_id, capability, provider_version, backing_provider_id, backing_provider_version)
        return MemoryProviderDurabilityEvidenceLookup(
            resolve_status=MemoryProviderDurabilityEvidenceResolveStatus.FOUND,
            evidence=self._evidence,
        )


def _session_restart_registry(
    provider_id: str,
    *,
    backing_provider_id: str | None = None,
) -> InMemoryMemoryProviderDurabilityEvidenceRegistry:
    registry = InMemoryMemoryProviderDurabilityEvidenceRegistry()
    registry.register(
        MemoryProviderDurabilityEvidence(
            provider_id=provider_id,
            capability=MemoryProviderCapabilityKind.SESSION_STORAGE,
            durability_status=MemoryProviderTrustedDurabilityStatus.DURABLE,
            qualification_run_id="run-af-c",
            reference_time_iso="2025-01-01T00:00:00+00:00",
            evidence_source="test_durability_registry",
            proof_kind=MemoryProviderDurabilityProofKind.RESTART_REOPEN,
            backing_provider_id=backing_provider_id,
        ),
    )
    return registry


def test_session_with_restart_evidence_passes_strict_posture(tmp_path: Path) -> None:
    env = _strict_product(
        MemoryProfile(
            enable_user_memory=True,
            enable_long_term_memory=True,
        ),
    )
    env.integration_profile = IntegrationProfile.lab_harness_preset()
    env.integration_profile.options = {
        **(env.integration_profile.options or {}),
        "sqlite": {"data_dir": str(tmp_path)},
    }
    qual = InMemoryMemoryProviderQualificationEvidenceRegistry()
    qual.register(
        MemoryProviderQualificationEvidence(
            provider_id="sqlite.user_profile",
            capability=MemoryProviderCapabilityKind.USER_PROFILE_STORE,
            status=MemoryProviderQualificationStatus.QUALIFIED,
            qualification_run_id="run-af-c",
            reference_time_iso="2025-01-01T00:00:00+00:00",
            evidence_source="test_registry",
        ),
    )
    durability = InMemoryMemoryProviderDurabilityEvidenceRegistry()
    for provider_id, capability in (
        ("sqlite.user_profile", MemoryProviderCapabilityKind.USER_PROFILE_STORE),
        ("sqlite.session_storage", MemoryProviderCapabilityKind.SESSION_STORAGE),
    ):
        durability.register(
            MemoryProviderDurabilityEvidence(
                provider_id=provider_id,
                capability=capability,
                durability_status=MemoryProviderTrustedDurabilityStatus.DURABLE,
                qualification_run_id="run-af-c",
                reference_time_iso="2025-01-01T00:00:00+00:00",
                evidence_source="test_durability_registry",
                proof_kind=MemoryProviderDurabilityProofKind.RESTART_REOPEN,
            ),
        )
    wiring = resolve_memory_platform_wiring(
        env,
        tenant_id="tenant-af-c",
        qualification_evidence_registry=qual,
        durability_evidence_registry=durability,
    )
    validate_organization_and_session_admission(
        env,
        session_storage=wiring.session_storage,
        organization_profile_store=wiring.organization_profile_store,
        durability_evidence_registry=durability,
    )


def test_conditional_document_store_without_restart_evidence_fails_strict() -> None:
    env = _strict_product(
        MemoryProfile(enable_user_memory=True, enable_long_term_memory=True),
    )
    storage = DocumentStoreSessionStorage(InMemoryDocumentStore())
    with pytest.raises(MemoryOrgSessionAdmissionError) as refusal:
        validate_organization_and_session_admission(
            env,
            session_storage=storage,
            organization_profile_store=None,
            durability_evidence_registry=InMemoryMemoryProviderDurabilityEvidenceRegistry(),
        )
    assert refusal.value.reason is MemoryOrgSessionAdmissionReason.SESSION_STORAGE_NOT_DURABLE


def test_in_memory_session_passes_when_persistent_memory_not_required() -> None:
    env = ApplicationEnvironmentProfile.product_defaults(profile_id="af.c.mem.nopersist")
    wiring = resolve_memory_platform_wiring(env, tenant_id="tenant-af-c")
    assert isinstance(wiring.session_storage, InMemorySessionStorage)
    validate_organization_and_session_admission(
        env,
        session_storage=wiring.session_storage,
        organization_profile_store=None,
    )


def test_enabled_episodic_recall_without_implementation_fails_closed() -> None:
    env = _strict_product(MemoryProfile(enable_session_vector_index=True))
    env.integration_profile = IntegrationProfile()
    with pytest.raises(MemoryOrgSessionAdmissionError) as refusal:
        build_session_manager_from_environment(env, tenant_id="tenant-af-c", rag_stack=None)
    assert refusal.value.reason is MemoryOrgSessionAdmissionReason.EPISODIC_RECALL_NOT_BOUND

    with pytest.raises(MemoryOrgSessionAdmissionError) as direct:
        validate_episodic_recall_composition_admission(
            env,
            session_turn_index_store=None,
        )
    assert direct.value.reason is MemoryOrgSessionAdmissionReason.EPISODIC_RECALL_NOT_BOUND


@pytest.mark.asyncio
async def test_sqlite_organization_profile_restart_evidence_admits_single_host(
    tmp_path: Path,
) -> None:
    from intergrax.runtime.organization.organization_profile import (
        OrganizationIdentity,
        OrganizationProfile,
    )
    from intergrax.runtime.organization.stores.sqlite_organization_profile_store import (
        SQLiteOrganizationProfileStore,
    )

    env = _strict_product(MemoryProfile(enable_org_memory=True))
    env.meta = env.meta.model_copy(update={"deployment_topology": DeploymentTopology.SINGLE_HOST})
    assert env.meta.required_persistence_topology is PersistenceTopology.DURABLE_SINGLE_HOST

    db_path = tmp_path / "org_restart.db"
    store = SQLiteOrganizationProfileStore(db_path=str(db_path))
    profile = OrganizationProfile(
        identity=OrganizationIdentity(organization_id="org-ii-0002", name="Acme"),
    )
    profile.system_instructions = "distinctive-ii-0002-restart-instructions"
    await store.save_profile(profile)
    store.close()

    reopened = SQLiteOrganizationProfileStore(db_path=str(db_path))
    reloaded = await reopened.get_profile("org-ii-0002")
    assert reloaded.system_instructions == "distinctive-ii-0002-restart-instructions"
    assert isinstance(reopened, SQLiteOrganizationProfileStore)

    durability = _session_restart_registry("sqlite.organization_profile")
    validate_organization_and_session_admission(
        env,
        session_storage=InMemorySessionStorage(),
        organization_profile_store=reopened,
        durability_evidence_registry=durability,
    )
    reopened.close()

    composition_env = _org_only_sqlite_env(
        deployment=DeploymentTopology.SINGLE_HOST,
        tmp_path=tmp_path,
    )
    wiring = resolve_memory_platform_wiring(
        composition_env,
        tenant_id="tenant-ii-0003-org",
        durability_evidence_registry=durability,
    )
    from intergrax.runtime.organization.stores.sqlite_organization_profile_store import (
        SQLiteOrganizationProfileStore,
    )

    assert isinstance(wiring.organization_profile_store, SQLiteOrganizationProfileStore)
    wiring.organization_profile_store.close()


def test_sqlite_organization_profile_multi_host_with_restart_evidence_refused(
    tmp_path: Path,
) -> None:
    from intergrax.runtime.organization.stores.sqlite_organization_profile_store import (
        SQLiteOrganizationProfileStore,
    )

    env = _strict_product(MemoryProfile(enable_org_memory=True))
    env.meta = env.meta.model_copy(update={"deployment_topology": DeploymentTopology.MULTI_HOST})
    assert env.meta.required_persistence_topology is PersistenceTopology.SHARED_MULTI_HOST

    store = SQLiteOrganizationProfileStore(db_path=str(tmp_path / "org_multi.db"))
    durability = _session_restart_registry("sqlite.organization_profile")

    with pytest.raises(MemoryOrgSessionAdmissionError) as refusal:
        validate_organization_and_session_admission(
            env,
            session_storage=InMemorySessionStorage(),
            organization_profile_store=store,
            durability_evidence_registry=durability,
        )
    assert refusal.value.reason is MemoryOrgSessionAdmissionReason.ORG_STORE_NOT_DURABLE
    message = str(refusal.value).lower()
    assert "shared" in message
    assert "atomic" in message
    store.close()

    composition_env = _org_only_sqlite_env(
        deployment=DeploymentTopology.MULTI_HOST,
        tmp_path=tmp_path,
    )
    with pytest.raises(MemoryOrgSessionAdmissionError) as composition_refusal:
        resolve_memory_platform_wiring(
            composition_env,
            tenant_id="tenant-ii-0003-org-multi",
            durability_evidence_registry=durability,
        )
    assert composition_refusal.value.reason is MemoryOrgSessionAdmissionReason.ORG_STORE_NOT_DURABLE
    comp_message = str(composition_refusal.value).lower()
    assert "shared" in comp_message
    assert "atomic" in comp_message


def test_sqlite_organization_profile_without_restart_evidence_refused(tmp_path: Path) -> None:
    from intergrax.runtime.organization.stores.sqlite_organization_profile_store import (
        SQLiteOrganizationProfileStore,
    )

    env = _strict_product(MemoryProfile(enable_org_memory=True))
    store = SQLiteOrganizationProfileStore(db_path=str(tmp_path / "org_no_evidence.db"))

    with pytest.raises(MemoryOrgSessionAdmissionError) as refusal:
        validate_organization_and_session_admission(
            env,
            session_storage=InMemorySessionStorage(),
            organization_profile_store=store,
            durability_evidence_registry=InMemoryMemoryProviderDurabilityEvidenceRegistry(),
        )
    assert refusal.value.reason is MemoryOrgSessionAdmissionReason.ORG_STORE_NOT_DURABLE
    assert "restart-reopen" in str(refusal.value).lower()
    store.close()

    composition_env = _org_only_sqlite_env(
        deployment=DeploymentTopology.SINGLE_HOST,
        tmp_path=tmp_path,
    )
    with pytest.raises(MemoryOrgSessionAdmissionError) as composition_refusal:
        resolve_memory_platform_wiring(
            composition_env,
            tenant_id="tenant-ii-0003-org-no-evidence",
            durability_evidence_registry=InMemoryMemoryProviderDurabilityEvidenceRegistry(),
        )
    assert composition_refusal.value.reason is MemoryOrgSessionAdmissionReason.ORG_STORE_NOT_DURABLE
    assert "restart-reopen" in str(composition_refusal.value).lower()


def test_document_store_session_with_restart_evidence_passes() -> None:
    env = _strict_product(
        MemoryProfile(enable_user_memory=True, enable_long_term_memory=True),
    )
    env.meta = env.meta.model_copy(update={"deployment_topology": DeploymentTopology.SINGLE_HOST})
    backing = InMemoryDocumentStore()
    storage = DocumentStoreSessionStorage(backing)
    durability = _session_restart_registry(
        "document_store.session_storage",
        backing_provider_id=None,
    )
    validate_organization_and_session_admission(
        env,
        session_storage=storage,
        organization_profile_store=None,
        durability_evidence_registry=durability,
        document_store_backing_provider_id=None,
    )


def test_document_store_session_multi_host_with_cas_and_restart_evidence_refused() -> None:
    class _SharedMultiHostConditionalBacking(InMemoryDocumentStore):
        @property
        def persistence_topology(self) -> PersistenceTopology:
            return PersistenceTopology.SHARED_MULTI_HOST

    env = _strict_product(
        MemoryProfile(enable_user_memory=True, enable_long_term_memory=True),
    )
    env.meta = env.meta.model_copy(update={"deployment_topology": DeploymentTopology.MULTI_HOST})
    assert env.meta.required_persistence_topology is PersistenceTopology.SHARED_MULTI_HOST
    backing = _SharedMultiHostConditionalBacking()
    storage = DocumentStoreSessionStorage(backing)
    durability = _session_restart_registry("document_store.session_storage")

    with pytest.raises(MemoryOrgSessionAdmissionError) as refusal:
        validate_organization_and_session_admission(
            env,
            session_storage=storage,
            organization_profile_store=None,
            durability_evidence_registry=durability,
        )
    assert refusal.value.reason is MemoryOrgSessionAdmissionReason.SESSION_STORAGE_NOT_DURABLE
    message = str(refusal.value).lower()
    assert "operation-level" in message
    assert "session" in message
    assert "history" in message
    assert "atomicity" in message


def test_document_store_session_multi_host_nonshared_backing_refused() -> None:
    env = _strict_product(
        MemoryProfile(enable_user_memory=True, enable_long_term_memory=True),
    )
    env.meta = env.meta.model_copy(update={"deployment_topology": DeploymentTopology.MULTI_HOST})
    backing = InMemoryDocumentStore()
    storage = DocumentStoreSessionStorage(backing)
    durability = _session_restart_registry("document_store.session_storage")

    with pytest.raises(MemoryOrgSessionAdmissionError) as refusal:
        validate_organization_and_session_admission(
            env,
            session_storage=storage,
            organization_profile_store=None,
            durability_evidence_registry=durability,
        )
    assert refusal.value.reason is MemoryOrgSessionAdmissionReason.SESSION_STORAGE_NOT_DURABLE
    message = str(refusal.value).lower()
    assert "shared multi-host" in message
    assert "operation-level" not in message


def test_sqlite_session_rejects_mismatched_returned_durability_version(tmp_path: Path) -> None:
    from intergrax.runtime.nexus.session.sqlite_session_storage import SQLiteSessionStorage

    env = _strict_product(
        MemoryProfile(enable_user_memory=True, enable_long_term_memory=True),
    )
    env.meta = env.meta.model_copy(update={"deployment_topology": DeploymentTopology.SINGLE_HOST})
    storage = SQLiteSessionStorage(db_path=str(tmp_path / "session_version_mismatch.db"))
    durability = _FoundMismatchedVersionDurabilityRegistry(
        MemoryProviderDurabilityEvidence(
            provider_id="sqlite.session_storage",
            capability=MemoryProviderCapabilityKind.SESSION_STORAGE,
            durability_status=MemoryProviderTrustedDurabilityStatus.DURABLE,
            qualification_run_id="run-ii-0004-session-version",
            reference_time_iso="2025-01-01T00:00:00+00:00",
            evidence_source="test_loose_durability_registry",
            proof_kind=MemoryProviderDurabilityProofKind.RESTART_REOPEN,
            provider_version="explicit-mismatched-release",
        ),
    )
    with pytest.raises(MemoryOrgSessionAdmissionError) as refusal:
        validate_organization_and_session_admission(
            env,
            session_storage=storage,
            organization_profile_store=None,
            durability_evidence_registry=durability,
        )
    assert refusal.value.reason is MemoryOrgSessionAdmissionReason.SESSION_STORAGE_NOT_DURABLE


def test_sqlite_organization_rejects_mismatched_returned_durability_version(
    tmp_path: Path,
) -> None:
    from intergrax.runtime.organization.stores.sqlite_organization_profile_store import (
        SQLiteOrganizationProfileStore,
    )

    env = _strict_product(MemoryProfile(enable_org_memory=True))
    env.meta = env.meta.model_copy(update={"deployment_topology": DeploymentTopology.SINGLE_HOST})
    store = SQLiteOrganizationProfileStore(db_path=str(tmp_path / "org_version_mismatch.db"))
    durability = _FoundMismatchedVersionDurabilityRegistry(
        MemoryProviderDurabilityEvidence(
            provider_id="sqlite.organization_profile",
            capability=MemoryProviderCapabilityKind.SESSION_STORAGE,
            durability_status=MemoryProviderTrustedDurabilityStatus.DURABLE,
            qualification_run_id="run-ii-0004-org-version",
            reference_time_iso="2025-01-01T00:00:00+00:00",
            evidence_source="test_loose_durability_registry",
            proof_kind=MemoryProviderDurabilityProofKind.RESTART_REOPEN,
            provider_version="explicit-mismatched-release",
        ),
    )
    with pytest.raises(MemoryOrgSessionAdmissionError) as refusal:
        validate_organization_and_session_admission(
            env,
            session_storage=InMemorySessionStorage(),
            organization_profile_store=store,
            durability_evidence_registry=durability,
        )
    assert refusal.value.reason is MemoryOrgSessionAdmissionReason.ORG_STORE_NOT_DURABLE
    store.close()


@pytest.mark.parametrize(
    ("identity_version", "evidence_version", "expected_match"),
    [
        (None, None, True),
        ("1", "1", True),
        ("1", "2", False),
        ("1", None, False),
        (None, "1", False),
    ],
)
def test_durability_evidence_identity_version_binding(
    identity_version: str | None,
    evidence_version: str | None,
    expected_match: bool,
) -> None:
    identity = MemoryProviderIdentity(
        provider_id="sqlite.session_storage",
        capability=MemoryProviderCapabilityKind.SESSION_STORAGE,
        source=MemoryProviderIdentitySource.BUILT_IN,
        provider_version=identity_version,
    )
    lookup = MemoryProviderDurabilityEvidenceLookup(
        resolve_status=MemoryProviderDurabilityEvidenceResolveStatus.FOUND,
        evidence=MemoryProviderDurabilityEvidence(
            provider_id="sqlite.session_storage",
            capability=MemoryProviderCapabilityKind.SESSION_STORAGE,
            durability_status=MemoryProviderTrustedDurabilityStatus.DURABLE,
            qualification_run_id="run-ii-0004-version-binding",
            reference_time_iso="2025-01-01T00:00:00+00:00",
            evidence_source="test_version_binding",
            proof_kind=MemoryProviderDurabilityProofKind.RESTART_REOPEN,
            provider_version=evidence_version,
        ),
    )
    assert _durability_evidence_identity_matches(identity, lookup) is expected_match


@pytest.mark.parametrize(
    ("backing_provider_id", "backing_provider_version"),
    [
        ("wrong-backing", None),
        (None, "wrong-backing-version"),
    ],
)
def test_durability_evidence_identity_backing_mismatch_still_refused(
    backing_provider_id: str | None,
    backing_provider_version: str | None,
) -> None:
    identity = MemoryProviderIdentity(
        provider_id="sqlite.session_storage",
        capability=MemoryProviderCapabilityKind.SESSION_STORAGE,
        source=MemoryProviderIdentitySource.BUILT_IN,
        provider_version="same-release",
        backing_provider_id="expected-backing",
        backing_provider_version="expected-backing-ver",
    )
    lookup = MemoryProviderDurabilityEvidenceLookup(
        resolve_status=MemoryProviderDurabilityEvidenceResolveStatus.FOUND,
        evidence=MemoryProviderDurabilityEvidence(
            provider_id="sqlite.session_storage",
            capability=MemoryProviderCapabilityKind.SESSION_STORAGE,
            durability_status=MemoryProviderTrustedDurabilityStatus.DURABLE,
            qualification_run_id="run-ii-0004-backing-binding",
            reference_time_iso="2025-01-01T00:00:00+00:00",
            evidence_source="test_backing_binding",
            proof_kind=MemoryProviderDurabilityProofKind.RESTART_REOPEN,
            provider_version="same-release",
            backing_provider_id=backing_provider_id,
            backing_provider_version=backing_provider_version,
        ),
    )
    assert not _durability_evidence_identity_matches(identity, lookup)
