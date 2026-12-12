# © Artur Czarnecki. All rights reserved.

"""Trust re-check of one runtime revision's enabled packages (F-D1-02, EX-D1-01, EX-D1-02)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from intergrax.agent_distribution.effective_roster_authority import (
    EffectiveRosterAuthorityService,
)
from intergrax.agent_distribution.errors import AgentPackageTrustError
from intergrax.agent_distribution.identity import AgentPackageIdentity
from intergrax.agent_distribution.package_trust import AgentPackageTrustCoordinator
from intergrax.agent_distribution.runtime_revision import RuntimeRevision
from intergrax.agent_distribution.stores import AgentInstallationStore
from intergrax.agent_distribution.trust import (
    AgentInstallationTrustRecord,
    AgentPackageTrustPolicy,
    AgentPackageTrustReasonCode,
    AgentPackageTrustRevocationState,
)


def assert_revision_packages_trust_admissible(
    revision: RuntimeRevision,
    *,
    roster_authority: EffectiveRosterAuthorityService,
    installation_store: AgentInstallationStore,
    coordinator: AgentPackageTrustCoordinator,
    revocation_state: AgentPackageTrustRevocationState,
    policy: AgentPackageTrustPolicy,
    evaluated_at: datetime,
    verify_attestation: Callable[[AgentInstallationTrustRecord, AgentPackageIdentity, AgentPackageTrustPolicy], None]
    | None = None,
) -> None:
    """Fail closed when an enabled package of ``revision`` is no longer admissible.

    An enabled entry without an installation or without a trust record is a denial, and so is
    an installation whose package digest is missing or differs from the roster entry's digest.
    ``verify_attestation`` re-verifies the stored attestation material and must raise to refuse;
    ``None`` means the caller composes no attestation verifier.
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
        if verify_attestation is not None:
            verify_attestation(installation.trust_record, installation.package_identity, policy)


__all__ = ["assert_revision_packages_trust_admissible"]
