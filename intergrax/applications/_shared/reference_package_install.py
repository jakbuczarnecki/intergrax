# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Installation and trust records for signed reference agent packages (W-09 / EX-D1-02).

Writes through ``AgentPlatformAdminService.install_agent`` only. A signature proves authenticity,
not qualification: the qualification status and its evidence are inputs per package, bound to the
digest that was qualified. Nothing here marks a package qualified on its own, and nothing enables
trust refusal in a host.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from intergrax.agent_distribution.admin_models import InstallAgentRequest, InstallationMutationResult
from intergrax.agent_distribution.admin_service import AgentPlatformAdminService
from intergrax.agent_distribution.agent_contract_authority import (
    PackageAgentContractAuthorityError,
    PackageAgentContractAuthorityRecord,
)
from intergrax.agent_distribution.agent_project_metadata import (
    AgentPackageContractDeclaration,
    AgentProjectMetadata,
)
from intergrax.agent_distribution.catalog import CatalogSourceIdentity
from intergrax.agent_distribution.errors import AgentPackageTrustError
from intergrax.agent_distribution.identity import AgentPackageIdentity
from intergrax.agent_distribution.package_attestation import (
    AgentPackageAttestationAlgorithm,
    AgentPackageAttestationVerificationRequest,
)
from intergrax.agent_distribution.package_trust import AgentPackageTrustCoordinator
from intergrax.agent_distribution.trust import (
    AgentDeliverySource,
    AgentInstallationTrustRecord,
    AgentPackageQualificationResult,
    AgentPackageTrustReasonCode,
    AgentQualificationEvidenceKind,
    AgentTrustAttestationMaterial,
)
from intergrax.applications._shared.production_agent_capability_runtime import (
    ProductionPackageTrustComposition,
)
from intergrax.applications._shared.reference_package_release import (
    BuiltReferencePackage,
    ReferencePackageReleaseError,
    reference_installation_id,
)
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_run import RequestIdentity


@dataclass(frozen=True, slots=True)
class SignedReferencePackage:
    package: BuiltReferencePackage
    attestation: AgentTrustAttestationMaterial


@dataclass(frozen=True, slots=True)
class ReferencePackageQualification:
    """Qualification decision made outside this module, for exactly ``package_digest``."""

    package_digest: str
    result: AgentPackageQualificationResult


def load_reference_release(manifest: Path) -> tuple[SignedReferencePackage, ...]:
    """Read a release manifest and refuse artifacts whose bytes differ from the signed digest."""
    packages: list[SignedReferencePackage] = []
    for entry in json.loads(manifest.read_text(encoding="utf-8"))["packages"]:
        identity = AgentPackageIdentity.model_validate(entry["package_identity"])
        artifact = (manifest.parent / entry["artifact_file"]).read_bytes()
        if f"sha256:{hashlib.sha256(artifact).hexdigest()}" != identity.package_digest:
            raise ReferencePackageReleaseError(
                f"artifact bytes do not match the signed digest: {entry['artifact_file']}"
            )
        packages.append(
            SignedReferencePackage(
                package=BuiltReferencePackage(
                    logical_agent_id=entry["logical_agent_id"],
                    identity=identity,
                    artifact=artifact,
                ),
                attestation=AgentTrustAttestationMaterial.model_validate(entry["attestation"]),
            )
        )
    return tuple(packages)


def _metadata_ref(identity: AgentPackageIdentity) -> str:
    return f"reference-package:{identity.distribution_package_id}:{identity.package_version}"


def _agent_contract(item: SignedReferencePackage, contracts: Mapping[str, AgentContract]) -> AgentContract:
    """The roster agent's own contract; ``contracts`` is keyed by logical agent id."""
    logical_id = item.package.logical_agent_id
    contract = contracts.get(logical_id)
    if contract is None or contract.id != logical_id:
        raise PackageAgentContractAuthorityError(f"no agent contract supplied for reference agent {logical_id!r}")
    return contract


def _declaration(contract: AgentContract) -> AgentPackageContractDeclaration:
    return AgentPackageContractDeclaration(
        contract_id=contract.id,
        contract_version=contract.version,
        capabilities=tuple(contract.capabilities),
        skill_ids=tuple(skill.skill_id for skill in contract.skills),
        tool_ids=tuple(tool.tool_id for tool in contract.extra_tools),
    )


class ReferencePackageMetadataProvider:
    """Project metadata of the released packages, for composing the installing admin service."""

    def __init__(
        self,
        packages: Sequence[SignedReferencePackage],
        *,
        contracts: Mapping[str, AgentContract],
    ) -> None:
        self._metadata = {
            _metadata_ref(item.package.identity): AgentProjectMetadata(
                distribution_package_id=item.package.identity.distribution_package_id,
                package_version=item.package.identity.package_version,
                declared_contracts=(_declaration(_agent_contract(item, contracts)),),
            )
            for item in packages
        }

    def get_metadata(self, agent_project_metadata_ref: str) -> AgentProjectMetadata | None:
        return self._metadata.get(agent_project_metadata_ref)


def _admitted_trust_record(
    item: SignedReferencePackage,
    qualification: ReferencePackageQualification,
    *,
    trust: ProductionPackageTrustComposition,
    catalog_source: CatalogSourceIdentity,
    delivery_source: AgentDeliverySource,
) -> AgentInstallationTrustRecord:
    identity = item.package.identity
    material = item.attestation
    supplied = qualification.result
    if not supplied.evidence or any(
        evidence.kind is AgentQualificationEvidenceKind.SIGNATURE_VERIFICATION for evidence in supplied.evidence
    ):
        raise AgentPackageTrustError(
            "qualification needs its own evidence; signature evidence comes from the verifier only",
            reason_code=AgentPackageTrustReasonCode.MISSING_REQUIRED_EVIDENCE.value,
        )
    signature = trust.attestation_verifier.verify_qualification_evidence(
        AgentPackageAttestationVerificationRequest(
            package_identity=identity,
            publisher_id=material.publisher_id,
            attestation_id=material.attestation_id,
            key_id=material.key_id,
            algorithm=AgentPackageAttestationAlgorithm(material.algorithm),
            signature_b64=material.signature_b64,
        )
    )
    decision = AgentPackageTrustCoordinator(attestation_verifier=trust.attestation_verifier).evaluate(
        package_identity=identity,
        catalog_source=catalog_source,
        delivery_source=delivery_source,
        publisher=supplied.publisher,
        policy=trust.policy_source(),
        qualification=dataclasses.replace(supplied, evidence=(signature, *supplied.evidence)),
        evidence_package_digest=qualification.package_digest,
        revocation_state=trust.revocation_state_source(),
        evaluated_at=trust.evaluation_time_source(),
    )
    record = decision.trust_record
    if record is None:
        raise AgentPackageTrustError(decision.reason, reason_code=decision.reason_code.value)
    # The admin service requires the attestation to be named by its signature evidence ref.
    refs = tuple(
        ref.model_copy(update={"evidence_id": material.attestation_id})
        if ref.kind is AgentQualificationEvidenceKind.SIGNATURE_VERIFICATION
        else ref
        for ref in record.trust_evidence_refs
    )
    return record.model_copy(update={"trust_evidence_refs": refs, "attestation_material": (material,)})


def install_reference_packages(
    *,
    admin: AgentPlatformAdminService,
    trust: ProductionPackageTrustComposition,
    application_id: str,
    application_environment_id: str,
    principal: RequestIdentity,
    packages: Sequence[SignedReferencePackage],
    qualifications: Mapping[str, ReferencePackageQualification],
    contracts: Mapping[str, AgentContract],
    catalog_source: CatalogSourceIdentity,
    delivery_source: AgentDeliverySource,
    artifact_store_ref: str,
) -> tuple[InstallationMutationResult, ...]:
    """Install every package into its roster slot; all trust decisions precede the first write.

    ``admin`` must be composed from the same ``trust`` and with ``ReferencePackageMetadataProvider``
    over the same ``contracts`` (real agent contracts keyed by logical agent id).
    """
    requests: list[InstallAgentRequest] = []
    for item in packages:
        logical_id = item.package.logical_agent_id
        identity = item.package.identity
        qualification = qualifications.get(logical_id)
        if qualification is None:
            raise AgentPackageTrustError(
                f"no qualification supplied for reference agent {logical_id!r}",
                reason_code=AgentPackageTrustReasonCode.MISSING_REQUIRED_EVIDENCE.value,
            )
        installation_id = reference_installation_id(application_environment_id, identity)
        package_store_ref = f"{artifact_store_ref}/{identity.distribution_package_id}"
        authority = PackageAgentContractAuthorityRecord.from_validated_contract(
            package_digest=identity.package_digest,
            distribution_package_id=identity.distribution_package_id,
            artifact_store_ref=package_store_ref,
            agent_project_metadata_ref=_metadata_ref(identity),
            contract=_agent_contract(item, contracts),
        )
        requests.append(
            InstallAgentRequest(
                mutation_id=f"reference-install:{installation_id}",
                installation_id=installation_id,
                installation_slot_id=f"slot-{logical_id}",
                package_identity=identity,
                artifact_store_ref=package_store_ref,
                package_contract_authority=(authority,),
                trust_record=_admitted_trust_record(
                    item,
                    qualification,
                    trust=trust,
                    catalog_source=catalog_source,
                    delivery_source=delivery_source,
                ),
                agent_project_metadata_ref=_metadata_ref(identity),
            )
        )
    return tuple(
        admin.install_agent(
            application_id=application_id,
            application_environment_id=application_environment_id,
            request=request,
            principal=principal,
        )
        for request in requests
    )


__all__ = [
    "ReferencePackageMetadataProvider",
    "ReferencePackageQualification",
    "SignedReferencePackage",
    "install_reference_packages",
    "load_reference_release",
]
