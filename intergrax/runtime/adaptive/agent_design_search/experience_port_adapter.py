# © Artur Czarnecki. All rights reserved.

"""ADAS production path to the Memory-owned trusted experience port (AHS-XP-03).

ADAS keeps references only. Publication and retrieval go through ``TrustedExperiencePort``; the
archive re-corroborates every retrieved reference. The path fails closed: a refused publication
raises ``ExperiencePublicationDenied`` and a refused or failing retrieval yields an empty,
truncated recall, so no experience supports a proposal. Deleted and held records are simply
not returned by Memory.
"""

from __future__ import annotations

import hashlib
from datetime import timedelta

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.canonical_payload_hash import canonical_json_bytes
from intergrax.memory.contracts.trusted_experience import (
    ExperienceMemoryError,
    ExperienceOutcomeKind,
    ExperiencePublicationRequest,
    ExperienceRetrievalQuery,
    ExperienceScope,
    TrustedExperiencePort,
)
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import AdasChangeScope, AgentDesignObjective
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    AdasExperienceReference,
    ExperienceError,
    ExperienceOutcome,
    ExperiencePublicationDenied,
    ExperienceQualificationError,
    derive_experience_reference,
)
from intergrax.runtime.adaptive.agent_design_search.experience_memory import (
    ApplicableExperience,
    ExperienceQuery,
    ExperienceRecall,
    RejectedExperience,
)

_OUTCOME = {
    ExperienceOutcome.VERIFIED_IMPROVEMENT: ExperienceOutcomeKind.VERIFIED_IMPROVEMENT,
    ExperienceOutcome.COUNTEREXAMPLE: ExperienceOutcomeKind.COUNTEREXAMPLE,
}
_CANDIDATE = "candidate="
_BOUND = 200

# The sealed ADAS evidence bundle carries no confidence value, so the adapter cannot read one from it.
# Confidence of a published LAB experience is therefore a configurable default, validated to 0..1 and
# applied uniformly; it is never a hidden literal and a caller may set it per composition.
DEFAULT_LAB_EXPERIENCE_CONFIDENCE = 0.8


class PortExperienceMemory:
    """Default ADAS experience memory: publish and recall only through the Memory port."""

    def __init__(
        self,
        *,
        port: TrustedExperiencePort,
        archive: AgentDesignArchive,
        confidence: float = DEFAULT_LAB_EXPERIENCE_CONFIDENCE,
    ) -> None:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be within 0..1")
        self._port = port
        self._archive = archive
        self._confidence = confidence

    def publish(
        self,
        identity: RequestIdentity,
        *,
        objective: AgentDesignObjective,
        candidate_id: str,
        retention: timedelta,
    ) -> AdasExperienceReference:
        if identity.tenant_id != objective.tenant_id:
            raise ExperienceError("identity tenant does not match the experience scope")
        publisher = (identity.user_id or "").strip()
        if not publisher:
            raise ExperiencePublicationDenied("a publisher identity is required")
        reference = derive_experience_reference(
            self._archive,
            candidate_id=candidate_id,
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            task_class=objective.task_class,
            domain=objective.target_capability,
        )
        digest = hashlib.sha256(canonical_json_bytes(objective.model_dump(mode="json"))).hexdigest()
        if digest != reference.objective_digest:
            raise ExperienceQualificationError("objective does not match the sealed evidence")
        request = ExperiencePublicationRequest(
            scope=ExperienceScope(reference.tenant_id, reference.workspace_id),
            publisher_id=publisher,
            experience_id=reference.experience_id,
            task_class=reference.task_class,
            domain=reference.domain,
            baseline_version=reference.baseline_version_id,
            candidate_version=reference.candidate_id,
            change_summary=(
                f"{reference.delta.surface}: {reference.delta.prior_value} -> {reference.delta.replacement_value}"
            ),
            applicable_conditions=(f"{_CANDIDATE}{reference.candidate_id}",),
            outcome=_OUTCOME[reference.outcome],
            evaluation_refs=(reference.evidence_bundle_digest,),
            failure_modes=(),
            provenance_ref=reference.evidence_bundle_id,
            observed_at=reference.observed_at,
            confidence=self._confidence,
            limitations=("LAB evidence only",),
            retention=retention,
            lab_only=True,  # published under a LAB consent: Memory returns it in the LAB environment only
        )
        try:
            self._port.publish(request)
        except ExperienceMemoryError as exc:
            raise ExperiencePublicationDenied(f"Memory refused the publication: {type(exc).__name__}") from exc
        return reference

    def recall(self, identity: RequestIdentity, query: ExperienceQuery) -> ExperienceRecall:
        if identity.tenant_id != query.tenant_id:
            return ExperienceRecall(truncated=True)
        try:
            found = self._port.retrieve(
                ExperienceRetrievalQuery(
                    scope=ExperienceScope(query.tenant_id, query.workspace_id),
                    task_class=query.task_class,
                    domain=query.domain,
                    reference_time=query.reference_time,
                    max_age=query.max_age,
                    min_confidence=query.min_confidence,
                    limit=_BOUND,
                )
            )
        except ExperienceMemoryError:
            return ExperienceRecall(truncated=True)  # fail closed: nothing supports a proposal
        accepted: list[ApplicableExperience] = []
        rejected: list[RejectedExperience] = []
        for item in found:
            candidates = [c[len(_CANDIDATE) :] for c in item.applicable_conditions if c.startswith(_CANDIDATE)]
            try:
                reference = derive_experience_reference(
                    self._archive,
                    candidate_id=candidates[0],
                    tenant_id=query.tenant_id,
                    workspace_id=query.workspace_id,
                    task_class=query.task_class,
                    domain=query.domain,
                )
            except (IndexError, ExperienceQualificationError, ValueError, PermissionError, LookupError):
                rejected.append(RejectedExperience(item.experience_id, "uncorroborated_evidence"))
                continue
            if reference.experience_id != item.experience_id:
                rejected.append(RejectedExperience(item.experience_id, "identity_mismatch"))
            elif reference.change_scope is AdasChangeScope.DOMAIN and (
                reference.task_class != query.task_class or reference.domain != query.domain
            ):
                rejected.append(RejectedExperience(item.experience_id, "not_applicable"))
            else:
                accepted.append(ApplicableExperience(reference=reference, confidence=item.confidence))
        return ExperienceRecall(experiences=tuple(accepted), rejected=tuple(rejected), truncated=len(found) >= _BOUND)


def build_default_experience_memory(
    *,
    port: TrustedExperiencePort,
    archive: AgentDesignArchive,
    confidence: float = DEFAULT_LAB_EXPERIENCE_CONFIDENCE,
) -> PortExperienceMemory:
    """The production composition entry: Memory port, never the LAB procedural store."""
    return PortExperienceMemory(port=port, archive=archive, confidence=confidence)
