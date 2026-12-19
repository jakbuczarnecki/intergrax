# © Artur Czarnecki. All rights reserved.

"""Attestation verification and the trust re-check of a runtime revision (F-D1-02, EX-D1-01, EX-D1-02)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from intergrax.agent_distribution.effective_roster_authority import (
    EffectiveRosterAuthorityService,
)
from intergrax.agent_distribution.errors import AgentPackageTrustError
from intergrax.agent_distribution.identity import AgentPackageIdentity
from intergrax.agent_distribution.package_attestation import (
    AgentPackageAttestationAlgorithm,
    AgentPackageAttestationVerificationRequest,
    AgentPackageAttestationVerifier,
)
from intergrax.agent_distribution.package_trust import AgentPackageTrustCoordinator
from intergrax.agent_distribution.runtime_revision import RuntimeRevision
from intergrax.agent_distribution.stores import AgentInstallationStore
from intergrax.agent_distribution.trust import (
    AgentInstallationTrustRecord,
    AgentPackageTrustPolicy,
    AgentPackageTrustReasonCode,
    AgentPackageTrustRevocationState,
    AgentQualificationEvidenceKind,
)


def assert_trust_record_attested(
    trust_record: AgentInstallationTrustRecord,
    package_identity: AgentPackageIdentity,
    policy: AgentPackageTrustPolicy,
    *,
    verifier: AgentPackageAttestationVerifier,
) -> None:
    """Verify the record's attestation material for the digest-pinned package (T-IGX-051-N Part A).

    Every material item must name a known algorithm, carry the record's publisher, be named by a
    signature-verification evidence ref and verify cryptographically; otherwise
    ``MALFORMED_EVIDENCE``. Under a policy with ``forbid_unsigned_or_unqualified``, a record without
    verified material is ``UNSIGNED_FORBIDDEN``, and a signature-verification evidence ref that no
    verified material backs is ``MALFORMED_EVIDENCE``.
    """
    signature_ref_ids = {
        ref.evidence_id
        for ref in trust_record.trust_evidence_refs
        if ref.kind is AgentQualificationEvidenceKind.SIGNATURE_VERIFICATION
    }
    verified_ids: set[str] = set()
    for item in trust_record.attestation_material:
        try:
            algorithm = AgentPackageAttestationAlgorithm(item.algorithm)
        except ValueError as exc:
            raise AgentPackageTrustError(
                "attestation material names an unsupported algorithm",
                reason_code=AgentPackageTrustReasonCode.MALFORMED_EVIDENCE.value,
            ) from exc
        if item.publisher_id != trust_record.publisher_identity_ref:
            raise AgentPackageTrustError(
                "attestation material publisher does not match the trust record publisher",
                reason_code=AgentPackageTrustReasonCode.MALFORMED_EVIDENCE.value,
            )
        if item.attestation_id not in signature_ref_ids:
            raise AgentPackageTrustError(
                "attestation material is not named by a signature verification evidence ref",
                reason_code=AgentPackageTrustReasonCode.MALFORMED_EVIDENCE.value,
            )
        result = verifier.verify(
            AgentPackageAttestationVerificationRequest(
                package_identity=package_identity,
                publisher_id=item.publisher_id,
                attestation_id=item.attestation_id,
                key_id=item.key_id,
                algorithm=algorithm,
                signature_b64=item.signature_b64,
            )
        )
        if not result.verified or result.publisher_id != trust_record.publisher_identity_ref:
            raise AgentPackageTrustError(
                "attestation material failed verification for the digest-pinned package",
                reason_code=AgentPackageTrustReasonCode.MALFORMED_EVIDENCE.value,
            )
        verified_ids.add(item.attestation_id)
    if not policy.forbid_unsigned_or_unqualified:
        return
    if not verified_ids:
        raise AgentPackageTrustError(
            "the trust policy forbids a package without verified attestation material",
            reason_code=AgentPackageTrustReasonCode.UNSIGNED_FORBIDDEN.value,
        )
    if signature_ref_ids - verified_ids:
        raise AgentPackageTrustError(
            "a signature verification evidence ref is not backed by verified attestation material",
            reason_code=AgentPackageTrustReasonCode.MALFORMED_EVIDENCE.value,
        )


def reassert_stored_attestation(
    trust_record: AgentInstallationTrustRecord,
    package_identity: AgentPackageIdentity,
    policy: AgentPackageTrustPolicy,
    *,
    verifier: AgentPackageAttestationVerifier,
) -> None:
    """Re-verify the attestation material stored with an installation (EX-D1-01).

    A record without material is not refused here: it was admitted without enforcement and is
    the recorded residual RES-AB-5 of T-IGX-051-N.
    """
    if not trust_record.attestation_material:
        return
    assert_trust_record_attested(trust_record, package_identity, policy, verifier=verifier)


def assert_revision_packages_trust_admissible(
    revision: RuntimeRevision,
    *,
    roster_authority: EffectiveRosterAuthorityService,
    installation_store: AgentInstallationStore,
    coordinator: AgentPackageTrustCoordinator,
    revocation_state: AgentPackageTrustRevocationState,
    policy: AgentPackageTrustPolicy,
    evaluated_at: datetime,
    verify_attestation: Callable[[AgentInstallationTrustRecord, AgentPackageIdentity, AgentPackageTrustPolicy], None],
) -> None:
    """Fail closed when an enabled package of ``revision`` is no longer admissible.

    An enabled entry without an installation or without a trust record is a denial, and so is
    an installation whose package digest is missing or differs from the roster entry's digest.
    ``verify_attestation`` re-verifies the stored attestation material and must raise to refuse.
    It has no default, so a caller cannot omit it silently.
    """
    roster = roster_authority.require_for_revision(revision)
    for entry in roster.entries:
        if not entry.effective_enablement:
            continue
        installation = (
            installation_store.get_installation(entry.active_installation_id)
            if entry.active_installation_id is not None
            else None
        )
        if installation is None or installation.trust_record is None:
            raise AgentPackageTrustError(
                "enabled roster entry lacks an installation trust record",
                reason_code=AgentPackageTrustReasonCode.MISSING_REQUIRED_EVIDENCE.value,
            )
        installed_digest = installation.package_identity.package_digest
        if not entry.package_digest or not installed_digest:
            raise AgentPackageTrustError(
                "enabled roster entry or its installation record lacks a package digest",
                reason_code=AgentPackageTrustReasonCode.MISSING_PACKAGE_DIGEST_EVIDENCE.value,
            )
        if entry.package_digest != installed_digest:
            raise AgentPackageTrustError(
                "enabled roster entry package digest does not match the installation record",
                reason_code=AgentPackageTrustReasonCode.PACKAGE_DIGEST_MISMATCH.value,
            )
        coordinator.assert_install_admission(
            trust_record=installation.trust_record,
            package_identity=installation.package_identity,
            revocation_state=revocation_state,
            policy=policy,
            evaluated_at=evaluated_at,
        )
        verify_attestation(installation.trust_record, installation.package_identity, policy)


__all__ = [
    "assert_revision_packages_trust_admissible",
    "assert_trust_record_attested",
    "reassert_stored_attestation",
]
