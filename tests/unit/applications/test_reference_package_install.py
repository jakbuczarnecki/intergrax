# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Install and admission of the reference packages with ephemeral keys.

The qualification inputs here are test stubs of an Operator decision; they qualify nothing real.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from intergrax.agent_distribution.admin_models import (
    AgentPlatformAdminGovernanceBlockedError,
    InstallAgentRequest,
)
from intergrax.agent_distribution.admin_service import AgentPlatformAdminService
from intergrax.agent_distribution.agent_contract_authority import PackageAgentContractAuthorityError
from intergrax.agent_distribution.agent_project_metadata import parse_agent_project_pyproject
from intergrax.agent_distribution.catalog import CatalogProviderKind, CatalogSourceIdentity
from intergrax.agent_distribution.control_plane_governance import MUTATION_TYPE_INSTALL_AGENT
from intergrax.agent_distribution.ed25519_package_attestation_verifier import (
    Ed25519PackageAttestationVerifier,
)
from intergrax.agent_distribution.errors import AgentPackageAttestationError, AgentPackageTrustError
from intergrax.agent_distribution.in_memory_stores import InMemoryAgentInstallationStore
from intergrax.agent_distribution.package_attestation import StaticPublisherVerificationKeyProvider
from intergrax.agent_distribution.package_trust import AgentPackageTrustCoordinator
from intergrax.agent_distribution.revision_trust_admission import (
    assert_revision_packages_trust_admissible,
    reassert_stored_attestation,
)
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
    sign_reference_package,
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
from intergrax.applications._shared.registry_projection_input_bundle import (
    build_reference_registry_projection_input_bundle,
)
from intergrax.contracts.runtime_policy_bundle import (
    PolicyBundleRule,
    build_immutable_runtime_policy_bundle,
)
from intergrax.core.qualification import QualificationEvidence, QualificationStatus
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from intergrax.runtime.governance.control_plane_mutation_policy import (
    bundle_backed_control_plane_mutation_evaluator,
)
from intergrax.runtime.policy.runtime_policy_bundle_evaluator import RuntimePolicyBundleEvaluator
from intergrax.runtime.security.security_audit_trail import SecurityAuditTrail

from research.contract import build_agent_contract
from research.research_agent import ResearchAgent
from research.summary_agent import SummaryAgent
from research_application.host.agent_builders import RESEARCH_AGENT_BUILDERS
from research_application.host.settings import ResearchBackendSettings
from research_application.host.wiring import build_research_environment_profile
from research_application.manifest import RESEARCH_APPLICATION_MANIFEST

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PUBLISHER = "test-publisher"
_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_SOURCE = CatalogSourceIdentity(catalog_source_id="test-reference", provider_kind=CatalogProviderKind.BUILTIN)
_CONTRACTS = {
    contract.id: contract for contract in (build_agent_contract(ResearchAgent), build_agent_contract(SummaryAgent))
}


class _Revocation:
    def __init__(self) -> None:
        self.state = AgentPackageTrustRevocationState()

    def __call__(self) -> AgentPackageTrustRevocationState:
        return self.state


def _public_bytes(key: Ed25519PrivateKey) -> bytes:
    return key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


def _signed_packages(key: Ed25519PrivateKey) -> tuple[SignedReferencePackage, ...]:
    """Sign in memory: the ephemeral private key never touches the disk."""
    return tuple(
        SignedReferencePackage(
            package=package,
            attestation=sign_reference_package(
                package,
                private_key=key,
                publisher_id=_PUBLISHER,
                key_id="test-key",
                public_key_bytes=_public_bytes(key),
            ),
        )
        for package in build_reference_host_packages("research", _REPO_ROOT).values()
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


def _install_allowing_boundary() -> ControlPlaneMutationAuthorizationBoundary:
    """Test stub of an Operator grant: the reference production policy does not allow install."""
    bundle = build_immutable_runtime_policy_bundle(
        bundle_id="test.reference_install",
        version="1.0.0",
        rules=(
            PolicyBundleRule(
                rule_id="test.reference_install.allow",
                description="Test-only install grant",
                match_action=MUTATION_TYPE_INSTALL_AGENT,
                effect="allow",
            ),
        ),
        issued_at=_NOW,
    )
    return ControlPlaneMutationAuthorizationBoundary(
        evaluator=bundle_backed_control_plane_mutation_evaluator(RuntimePolicyBundleEvaluator(bundle)),
    )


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
    roster_authority: object
    installation_store: object

    def install(self, qualifications: dict[str, ReferencePackageQualification] | None = None) -> tuple:
        return install_reference_packages(
            admin=self.admin,
            trust=self.trust,
            application_id=RESEARCH_APPLICATION_MANIFEST.app_id,
            application_environment_id=self.environment_id,
            principal=self.principal,
            packages=self.packages,
            qualifications=_qualifications(self.packages) if qualifications is None else qualifications,
            contracts=_CONTRACTS,
            catalog_source=_SOURCE,
            delivery_source=AgentDeliverySource.BUILTIN,
            artifact_store_ref="reference://release",
        )


def _scenario(
    *,
    trusted_key: Ed25519PrivateKey | None = None,
    boundary: ControlPlaneMutationAuthorizationBoundary | None = None,
) -> _Scenario:
    key = Ed25519PrivateKey.generate()
    packages = _signed_packages(key)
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
            metadata_provider=ReferencePackageMetadataProvider(packages, contracts=_CONTRACTS),
            materialization_service=None,
            dependency_resolver=None,
            mutation_authorization_boundary=boundary or _install_allowing_boundary(),
            environment_tenant_resolver=governance.environment_tenant_resolver,
            package_trust=trust,
        ),
    )
    bundle = build_reference_registry_projection_input_bundle(
        RESEARCH_APPLICATION_MANIFEST,
        env,
        builders=RESEARCH_AGENT_BUILDERS,
        reference_packages=build_reference_host_packages("research", _REPO_ROOT),
    )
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
        roster_authority=composition.agent_platform_runtime.effective_roster_authority,
        installation_store=InMemoryAgentInstallationStore(composition.agent_platform_runtime.distribution_state),
    )


def _assert_denied(scenario: _Scenario, reason_code: str) -> None:
    with pytest.raises(AgentPackageTrustError) as denied:
        scenario.admin.assert_revision_trust_admissible(scenario.revision)
    assert denied.value.reason_code == reason_code


def test_installed_release_is_admissible_and_roster_pins_artifact_bytes() -> None:
    scenario = _scenario()

    results = scenario.install()

    scenario.admin.assert_revision_trust_admissible(scenario.revision)
    installed = {result.installation.installation_id: result.installation for result in results}
    for entry in scenario.roster.entries:
        installation = installed[entry.active_installation_id]
        assert entry.package_digest == installation.package_digest
        assert entry.distribution_package_id == installation.distribution_package_id
    assert len({entry.package_digest for entry in scenario.roster.entries}) == 2


def test_all_nine_roster_agents_have_distinct_normalized_artifacts() -> None:
    built = [
        package
        for application in REFERENCE_PACKAGE_SOURCES
        for package in build_reference_host_packages(application, _REPO_ROOT).values()
    ]
    assert len(built) == 9
    assert len({package.identity.package_digest for package in built}) == 9
    assert not [package for package in built if "_" in package.identity.distribution_package_id]


def test_revision_without_installations_is_denied() -> None:
    _assert_denied(_scenario(), "missing_required_evidence")


def test_reference_production_policy_does_not_grant_install() -> None:
    env = build_research_environment_profile(ResearchBackendSettings.from_env())
    governance = build_reference_production_control_plane_governance(env)
    scenario = _scenario(boundary=governance.mutation_authorization_boundary)

    with pytest.raises(AgentPlatformAdminGovernanceBlockedError):
        scenario.install()


def test_unsigned_trust_record_is_refused() -> None:
    scenario = _scenario()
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


def test_wrong_publisher_key_installs_nothing() -> None:
    scenario = _scenario(trusted_key=Ed25519PrivateKey.generate())

    with pytest.raises(AgentPackageAttestationError):
        scenario.install()

    _assert_denied(scenario, "missing_required_evidence")


def test_missing_or_insufficient_qualification_installs_nothing() -> None:
    scenario = _scenario()

    with pytest.raises(AgentPackageTrustError):
        scenario.install(qualifications={})
    with pytest.raises(AgentPackageTrustError) as denied:
        scenario.install(qualifications=_qualifications(scenario.packages, QualificationStatus.NOT_QUALIFIED))

    assert denied.value.reason_code == "insufficient_qualification_status"
    _assert_denied(scenario, "missing_required_evidence")


@pytest.mark.parametrize("revoked", ["publisher", "digest"])
def test_revocation_after_install_denies_admission(revoked: str) -> None:
    scenario = _scenario()
    scenario.install()
    if revoked == "publisher":
        scenario.revocation.state = AgentPackageTrustRevocationState(revoked_publisher_ids=frozenset({_PUBLISHER}))
        _assert_denied(scenario, "publisher_revoked")
    else:
        scenario.revocation.state = AgentPackageTrustRevocationState(
            revoked_package_digests=frozenset({scenario.roster.entries[0].package_digest})
        )
        _assert_denied(scenario, "package_digest_revoked")


class _RewrittenDigestStore:
    """Installation store whose records are self-consistent but carry ``digest``."""

    def __init__(self, inner: object, digest: str) -> None:
        self._inner = inner
        self._digest = digest

    def get_installation(self, installation_id: str) -> object:
        record = self._inner.get_installation(installation_id)
        update = {"package_digest": self._digest}
        return record.model_copy(
            update={
                "package_identity": record.package_identity.model_copy(update=update),
                "trust_record": record.trust_record.model_copy(update=update),
            }
        )


@pytest.mark.parametrize(
    ("digest", "reason_code"),
    [(f"sha256:{'0' * 64}", "package_digest_mismatch"), ("", "missing_package_digest_evidence")],
)
def test_installation_digest_differing_from_roster_is_denied(digest: str, reason_code: str) -> None:
    scenario = _scenario()
    scenario.install()

    with pytest.raises(AgentPackageTrustError) as denied:
        assert_revision_packages_trust_admissible(
            scenario.revision,
            roster_authority=scenario.roster_authority,
            installation_store=_RewrittenDigestStore(scenario.installation_store, digest),
            coordinator=AgentPackageTrustCoordinator(),
            revocation_state=scenario.revocation(),
            policy=scenario.trust.policy_source(),
            evaluated_at=_NOW,
            verify_attestation=partial(reassert_stored_attestation, verifier=scenario.trust.attestation_verifier),
        )

    assert denied.value.reason_code == reason_code


def test_declared_contracts_match_the_package_declarations() -> None:
    packages = _signed_packages(Ed25519PrivateKey.generate())
    provider = ReferencePackageMetadataProvider(packages, contracts=_CONTRACTS)
    pyproject = (_REPO_ROOT / "agents" / "research" / "pyproject.toml").read_text(encoding="utf-8")
    owned = {item.contract_id: item for item in parse_agent_project_pyproject(pyproject).declared_contracts}

    for item in packages:
        identity = item.package.identity
        metadata = provider.get_metadata(
            f"reference-package:{identity.distribution_package_id}:{identity.package_version}"
        )
        assert metadata.declared_contracts == (owned[item.package.logical_agent_id],)


def test_missing_agent_contract_is_refused() -> None:
    packages = _signed_packages(Ed25519PrivateKey.generate())

    with pytest.raises(PackageAgentContractAuthorityError, match="no agent contract"):
        ReferencePackageMetadataProvider(packages, contracts={"research": _CONTRACTS["research"]})


def test_tampered_artifact_bytes_are_refused(tmp_path: Path) -> None:
    entries = []
    for item in _signed_packages(Ed25519PrivateKey.generate()):
        name = f"{item.package.identity.distribution_package_id}.zip"
        (tmp_path / name).write_bytes(item.package.artifact)
        entries.append(
            {
                "logical_agent_id": item.package.logical_agent_id,
                "artifact_file": name,
                "package_identity": item.package.identity.model_dump(mode="json"),
                "attestation": item.attestation.model_dump(mode="json"),
            }
        )
    manifest = tmp_path / "research-release.json"
    manifest.write_text(json.dumps({"packages": entries}), encoding="utf-8")
    assert len(load_reference_release(manifest)) == 2

    artifact = tmp_path / entries[0]["artifact_file"]
    artifact.write_bytes(artifact.read_bytes() + b"x")

    with pytest.raises(ReferencePackageReleaseError, match="do not match"):
        load_reference_release(manifest)
