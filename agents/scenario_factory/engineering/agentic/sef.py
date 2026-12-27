# © Artur Czarnecki. All rights reserved.

"""What SFX reads from and sends to SEF-X: a typed Protocol, not the SEF-X contract.

SEF-X publishes no schema yet; ``ASF-SEF-MASTER-PLAN.md`` lists only field names of
CON-N-01 (intent), CON-N-02 (execution record), CON-N-03 (workspace lease), CON-N-04
(delivery manifest) and CON-E-05 (evidence bundle). The views below use those names.
Every member marked PENDING is something SFX must read that SEF-X has not published:
it stays provisional until the SEF owner issues the contract. No real SEF-X is imported
or called (GATE-SEF-CONSUME is open), and the client has no merge operation (HO-6).
"""

from __future__ import annotations

from typing import Annotated, Literal, Protocol

from agents.scenario_factory.contracts import SefIntentDraft, SefJobRef
from agents.scenario_factory.contracts.base import (
    ActorKind,
    ArrayOf,
    Digest,
    GitSha,
    Identifier,
    SemVer,
    SfxContractModel,
    Timestamp,
    bounded,
    sorted_set,
)

SefText = Annotated[str, bounded(1000)]


class SefExecutionView(SfxContractModel):
    """CON-N-02; ``state`` is a state name of the published SEF execution FSM."""

    job_id: Identifier
    intent_id: Identifier  # PENDING
    state: Identifier
    head_sha: GitSha
    lease_id: Identifier


class SefLeaseView(SfxContractModel):
    """CON-N-03."""

    lease_id: Identifier
    root_path: SefText
    tenant_id: Identifier
    expires_at: Timestamp
    allowed_prefixes: Annotated[ArrayOf[SefText], sorted_set()]


class SefArtifactDigest(SfxContractModel):
    """One entry of CON-N-04 ``artifact_digests``; the path and digest pairing is PENDING."""

    path: SefText
    digest: Digest


class SefManifestView(SfxContractModel):
    """CON-N-04."""

    pr_url: SefText
    artifact_digests: Annotated[ArrayOf[SefArtifactDigest], sorted_set("path")]
    evidence_bundle_digest: Digest
    job_id: Identifier  # PENDING
    tenant_id: Identifier  # PENDING
    blueprint_digest: Digest  # PENDING: HO-1 needs D_bp in the bundle
    package_version: SemVer  # PENDING


class SefEvidenceBundleView(SfxContractModel):
    """CON-E-05."""

    bundle_digest: Digest
    head_sha: GitSha  # PENDING: HO-7 needs the bundle pinned to a SHA


class SefEgressView(SfxContractModel):
    """PENDING as a whole: SEF-X publishes no egress evidence (C-SEF-02 is open)."""

    job_id: Identifier
    lease_id: Identifier
    deny_egress: bool
    enforcement: Literal["PROVIDER_ENFORCED", "DECLARED_ONLY"]
    enforcement_evidence_digest: Digest | None


class SefMergeView(SfxContractModel):
    """PENDING as a whole: who merged the delivery (HO-6)."""

    merged: bool
    merged_by_kind: ActorKind | None


class SefDeliveryView(SfxContractModel):
    """What one job delivered; an absent part fails its check."""

    execution: SefExecutionView | None
    manifest: SefManifestView | None
    evidence_bundle: SefEvidenceBundleView | None
    lease: SefLeaseView | None
    egress: SefEgressView | None
    merge: SefMergeView | None


class SefEngineeringClient(Protocol):
    """The consumed SEF-X surface; every call is tenant-scoped (PENDING: CON-N-01 has no tenant)."""

    def find_job(self, *, tenant_id: str, intent_id: str) -> SefJobRef | None:
        """The job already created for this intent, else ``None`` (PENDING: boundary recovery)."""
        ...

    def submit_intent(self, *, tenant_id: str, intent: SefIntentDraft) -> SefJobRef:
        """Submit a human's intent; ``intent_id`` is the idempotency key (PENDING)."""
        ...

    def read_delivery(self, *, tenant_id: str, job_id: str) -> SefDeliveryView | None: ...
