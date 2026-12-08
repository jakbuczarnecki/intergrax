# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Install and admission of the reference packages with ephemeral keys.

The qualification inputs here are test stubs of an Operator decision; they qualify nothing real.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)
from intergrax.agent_distribution.admin_models import InstallAgentRequest
from intergrax.agent_distribution.admin_service import AgentPlatformAdminService
from intergrax.agent_distribution.catalog import CatalogProviderKind, CatalogSourceIdentity
from intergrax.agent_distribution.ed25519_package_attestation_verifier import (
    Ed25519PackageAttestationVerifier,
)
from intergrax.agent_distribution.errors import AgentPackageAttestationError, AgentPackageTrustError
from intergrax.agent_distribution.package_attestation import StaticPublisherVerificationKeyProvider
from intergrax.agent_distribution.trust import (
    AgentDeliverySource,
    AgentInstallationTrustRecord,
    AgentPackageQualificationResult,
    AgentPackageTrustPolicy,
    AgentPackageTrustRevocationState,
    AgentPublisherIdentity,
    AgentQualificationEvidenceKind,
    AgentTrustEvidenceRef,
)
from intergrax.applications._shared.production_agent_capability_runtime import (
    ProductionAgentPlatformAdminConfig,
    ProductionPackageTrustComposition,
    build_production_agent_platform_admin_service,
)
from intergrax.applications._shared.production_process_composition import (
    create_reference_production_process_composition,
)
from intergrax.applications._shared.reference_package_install import (
    ReferencePackageMetadataProvider,
    ReferencePackageQualification,
    SignedReferencePackage,
    install_reference_packages,
    load_reference_release,
)
from intergrax.applications._shared.reference_package_release import (
    REFERENCE_PACKAGE_SOURCES,
    ReferencePackageReleaseError,
    build_reference_host_packages,
    release_reference_packages,
)
from intergrax.applications._shared.reference_production_governance_wiring import (
    build_reference_production_control_plane_governance,
)
from intergrax.applications._shared.reference_production_lifecycle import (
    wire_reference_production_lifecycle_services,
)
from intergrax.applications._shared.reference_runtime_materialization import (
    prepare_reference_runtime_materialization,
)
from intergrax.core.qualification import QualificationEvidence, QualificationStatus
from intergrax.runtime.security.security_audit_trail import SecurityAuditTrail

from research_application.host.reference_lifecycle_input import build_research_reference_lifecycle_input
from research_application.host.settings import ResearchBackendSettings
from research_application.host.wiring import build_research_environment_profile
from research_application.manifest import RESEARCH_APPLICATION_MANIFEST

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PUBLISHER = "test-publisher"
_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_SOURCE = CatalogSourceIdentity(catalog_source_id="test-reference", provider_kind=CatalogProviderKind.BUILTIN)


@pytest.fixture(autouse=True)
def _stub_host_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    from testing_support.builder import MeteringFakeLLMAdapter

    adapter = MeteringFakeLLMAdapter()

    def _resolve(env: object, agent_override: object | None = None, **_: object) -> object:
        del env
        return agent_override or adapter

    monkeypatch.setattr("intergrax.applications._shared.llm_resolver.resolve_llm_adapter", _resolve)


class _Revocation:
    def __init__(self) -> None:
        self.state = AgentPackageTrustRevocationState()

    def __call__(self) -> AgentPackageTrustRevocationState:
        return self.state


def _public_bytes(key: Ed25519PrivateKey) -> bytes:
    return key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


def _release(tmp_path: Path, key: Ed25519PrivateKey) -> Path:
    private_file = tmp_path / "publisher.pem"
    private_file.write_bytes(key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
    public_file = tmp_path / "publisher.pub"
    public_file.write_text(base64.b64encode(_public_bytes(key)).decode("ascii"), encoding="ascii")
    return release_reference_packages(
        application="research",
        repo_root=_REPO_ROOT,
        output_dir=tmp_path / "out",
        private_key_file=private_file,
        public_key_file=public_file,
        publisher_id=_PUBLISHER,
        key_id="test-key",
    )


def _qualifications(
    packages: tuple[SignedReferencePackage, ...],
    status: QualificationStatus = QualificationStatus.PRODUCTION_QUALIFIED,
) -> dict[str, ReferencePackageQualification]:
    return {
        item.package.logical_agent_id: ReferencePackageQualification(
            package_digest=item.package.identity.package_digest,
            result=AgentPackageQualificationResult(
                publisher=AgentPublisherIdentity(publisher_id=_PUBLISHER),
                status=status,
                evidence=(
                    QualificationEvidence(
                        kind=AgentQualificationEvidenceKind.DOMAIN_QUALIFICATION,
                        code="test_stub",
                        ref="test-stub:not-a-real-qualification",
                    ),
                ),
                reason="test stub",
                delivery_source=AgentDeliverySource.BUILTIN,
                qualified_at=_NOW,
            ),
        )
        for item in packages
    }


@dataclass
class _Scenario:
    admin: AgentPlatformAdminService
    trust: ProductionPackageTrustComposition
    revocation: _Revocation
    packages: tuple[SignedReferencePackage, ...]
    principal: object
    environment_id: str
    revision: object
    roster: object

    def install(self, qualifications: dict[str, ReferencePackageQualification] | None = None) -> tuple:
        return install_reference_packages(
            admin=self.admin,
            trust=self.trust,
            application_id=RESEARCH_APPLICATION_MANIFEST.app_id,
            application_environment_id=self.environment_id,
            principal=self.principal,
            packages=self.packages,
            qualifications=_qualifications(self.packages) if qualifications is None else qualifications,
            catalog_source=_SOURCE,
            delivery_source=AgentDeliverySource.BUILTIN,
            artifact_store_ref="reference://release",
        )


def _scenario(tmp_path: Path, *, trusted_key: Ed25519PrivateKey | None = None) -> _Scenario:
    key = Ed25519PrivateKey.generate()
    packages = load_reference_release(_release(tmp_path, key))
    settings = ResearchBackendSettings.from_env()
    env = build_research_environment_profile(settings)
    governance = build_reference_production_control_plane_governance(env)
    composition = create_reference_production_process_composition()
    revocation = _Revocation()
    trust = ProductionPackageTrustComposition(
        attestation_verifier=Ed25519PackageAttestationVerifier(
            key_provider=StaticPublisherVerificationKeyProvider(
                {(_PUBLISHER, "test-key"): _public_bytes(trusted_key or key)}
            )
        ),
        revocation_state_source=revocation,
        policy_source=AgentPackageTrustPolicy,
        evaluation_time_source=lambda: _NOW,
        lifecycle_evidence_trail=SecurityAuditTrail(),
        is_lab=False,
    )
    admin = build_production_agent_platform_admin_service(
        agent_platform_runtime=composition.agent_platform_runtime,
        lifecycle_services=wire_reference_production_lifecycle_services(composition),
        admin_config=ProductionAgentPlatformAdminConfig(
            metadata_provider=ReferencePackageMetadataProvider(packages),
            materialization_service=None,
            dependency_resolver=None,
            mutation_authorization_boundary=governance.mutation_authorization_boundary,
            environment_tenant_resolver=governance.environment_tenant_resolver,
            package_trust=trust,
        ),
    )
    bundle, _ = build_research_reference_lifecycle_input(settings)
    prepare_reference_runtime_materialization(composition.agent_platform_runtime.stores, bundle)
    return _Scenario(
        admin=admin,
        trust=trust,
        revocation=revocation,
        packages=packages,
        principal=governance.principal,
        environment_id=env.profile_id,
        revision=bundle.runtime_revision,
        roster=bundle.effective_roster,
    )


def _assert_denied(scenario: _Scenario, reason_code: str) -> None:
    with pytest.raises(AgentPackageTrustError) as denied:
        scenario.admin.assert_revision_trust_admissible(scenario.revision)
    assert denied.value.reason_code == reason_code


def test_installed_release_is_admissible_and_roster_pins_artifact_bytes(tmp_path: Path) -> None:
    scenario = _scenario(tmp_path)

    results = scenario.install()

    scenario.admin.assert_revision_trust_admissible(scenario.revision)
    installed = {result.installation.installation_id: result.installation for result in results}
    for entry in scenario.roster.entries:
        installation = installed[entry.active_installation_id]
        assert entry.package_digest == installation.package_digest
        assert entry.distribution_package_id == installation.distribution_package_id
    assert len({entry.package_digest for entry in scenario.roster.entries}) == 2


def test_all_eight_roster_agents_have_distinct_normalized_artifacts() -> None:
    built = [
        package
        for application in REFERENCE_PACKAGE_SOURCES
        for package in build_reference_host_packages(application, _REPO_ROOT).values()
    ]
    assert len(built) == 8
    assert len({package.identity.package_digest for package in built}) == 8
    assert not [package for package in built if "_" in package.identity.distribution_package_id]


def test_revision_without_installations_is_denied(tmp_path: Path) -> None:
    _assert_denied(_scenario(tmp_path), "missing_required_evidence")


def test_unsigned_trust_record_is_refused(tmp_path: Path) -> None:
    scenario = _scenario(tmp_path)
    identity = scenario.packages[0].package.identity
    entry = scenario.roster.entries[0]

    with pytest.raises(AgentPackageTrustError) as denied:
        scenario.admin.install_agent(
            application_id=RESEARCH_APPLICATION_MANIFEST.app_id,
            application_environment_id=scenario.environment_id,
            principal=scenario.principal,
            request=InstallAgentRequest(
                mutation_id="unsigned",
                installation_id=entry.active_installation_id,
                installation_slot_id=entry.installation_slot_id,
                package_identity=identity,
                artifact_store_ref="reference://release",
                agent_project_metadata_ref="unused",
                trust_record=AgentInstallationTrustRecord(
                    trust_evidence_refs=(
                        AgentTrustEvidenceRef(
                            evidence_id="stub", kind=AgentQualificationEvidenceKind.DOMAIN_QUALIFICATION
                        ),
                    ),
                    qualification_status=QualificationStatus.PRODUCTION_QUALIFIED,
                    package_digest=identity.package_digest,
                    publisher_identity_ref=_PUBLISHER,
                    source_provider_id=_SOURCE.catalog_source_id,
                ),
            ),
        )

    assert denied.value.reason_code == "unsigned_forbidden"
    _assert_denied(scenario, "missing_required_evidence")


def test_wrong_publisher_key_installs_nothing(tmp_path: Path) -> None:
    scenario = _scenario(tmp_path, trusted_key=Ed25519PrivateKey.generate())

    with pytest.raises(AgentPackageAttestationError):
        scenario.install()

    _assert_denied(scenario, "missing_required_evidence")


def test_missing_or_insufficient_qualification_installs_nothing(tmp_path: Path) -> None:
    scenario = _scenario(tmp_path)

    with pytest.raises(AgentPackageTrustError):
        scenario.install(qualifications={})
    with pytest.raises(AgentPackageTrustError) as denied:
        scenario.install(qualifications=_qualifications(scenario.packages, QualificationStatus.NOT_QUALIFIED))

    assert denied.value.reason_code == "insufficient_qualification_status"
    _assert_denied(scenario, "missing_required_evidence")


@pytest.mark.parametrize("revoked", ["publisher", "digest"])
def test_revocation_after_install_denies_admission(tmp_path: Path, revoked: str) -> None:
    scenario = _scenario(tmp_path)
    scenario.install()
    if revoked == "publisher":
        scenario.revocation.state = AgentPackageTrustRevocationState(revoked_publisher_ids=frozenset({_PUBLISHER}))
        _assert_denied(scenario, "publisher_revoked")
    else:
        scenario.revocation.state = AgentPackageTrustRevocationState(
            revoked_package_digests=frozenset({scenario.roster.entries[0].package_digest})
        )
        _assert_denied(scenario, "package_digest_revoked")


def test_tampered_artifact_bytes_are_refused(tmp_path: Path) -> None:
    manifest = _release(tmp_path, Ed25519PrivateKey.generate())
    artifact = next(manifest.parent.glob("*.zip"))
    artifact.write_bytes(artifact.read_bytes() + b"x")

    with pytest.raises(ReferencePackageReleaseError, match="do not match"):
        load_reference_release(manifest)
