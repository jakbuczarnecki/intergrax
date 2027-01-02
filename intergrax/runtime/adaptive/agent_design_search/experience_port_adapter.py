# © Artur Czarnecki. All rights reserved.

"""ADAS production path to the Memory-owned trusted experience port (AHS-XP-03).

ADAS keeps references only. Publication and retrieval go through ``TrustedExperiencePort``; the
archive re-corroborates every retrieved reference. The path fails closed: a refused publication
raises ``ExperiencePublicationDenied`` and a refused or failing retrieval yields an empty,
truncated recall, so no experience supports a proposal. Deleted, held, quarantined and demoted
records are simply not returned by Memory. A failed Memory write raises ``ExperiencePublicationFailed``
and a quarantined publication is reported as denied.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import timedelta

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.canonical_payload_hash import canonical_json_bytes
from intergrax.memory.contracts.experience_quality import ExperienceWriteFailed
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperienceMemoryError,
    ExperienceOutcomeKind,
    ExperiencePublicationRequest,
    ExperienceRetrievalQuery,
    ExperienceScope,
    TrustedExperiencePort,
)
from intergrax.memory.experience_quality import NO_REGRESSION_FAILURE_MODE
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import AdasChangeScope, AgentDesignObjective
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    AdasExperienceReference,
    ExperienceError,
    ExperienceOutcome,
    ExperiencePublicationDenied,
    ExperiencePublicationFailed,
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


def _failure_modes(reference: AdasExperienceReference) -> tuple[str, ...]:
    """ "Rejected with reason": the evaluated candidate did not beat the retained baseline."""
    if reference.outcome is not ExperienceOutcome.COUNTEREXAMPLE:
        return ()
    return ("baseline_retained",) if reference.harmful else ("baseline_retained", NO_REGRESSION_FAILURE_MODE)


@dataclass(frozen=True, slots=True)
class RefusedExperienceRecall(ExperienceRecall):
    """Memory refused the read: nothing supports a proposal, and it is not "no experience"."""

    truncated: bool = True
    reason_code: str = "experience_read_not_authorized"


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
            evaluation_refs=(
                reference.evidence_bundle_digest,
                reference.baseline_evaluation_digest,
                reference.candidate_evaluation_digest,
            ),
            failure_modes=_failure_modes(reference),
            provenance_ref=reference.evidence_bundle_id,
            observed_at=reference.observed_at,
            confidence=self._confidence,
            limitations=("LAB evidence only",),
            retention=retention,
            lab_only=True,  # published under a LAB consent: Memory returns it in the LAB environment only
        )
        try:
            authorization = self._port.publish(request)
        except ExperienceWriteFailed as exc:
            raise ExperiencePublicationFailed("Memory did not complete the write") from exc
        except ExperienceMemoryError as exc:
            raise ExperiencePublicationDenied(f"Memory refused the publication: {type(exc).__name__}") from exc
        if authorization.quarantined:
            raise ExperiencePublicationDenied("Memory quarantined the experience")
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
                ),
                caller_id=identity.user_id or "",
            )
        except ExperienceAuthorizationDenied:
            return RefusedExperienceRecall()  # stated, and never fails the search
        except ExperienceMemoryError:
            return ExperienceRecall(truncated=True)  # fail closed: nothing supports a proposal
        accepted: list[ApplicableExperience] = []
        rejected: list[RejectedExperience] = []
        for item in found:
            if item.scope != ExperienceScope(query.tenant_id, query.workspace_id):
                rejected.append(RejectedExperience(item.experience_id, "foreign_scope"))
                continue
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


class ArchiveExperienceProvenanceVerifier:
    """Publication provenance checked against the sealed ADAS evidence; wire it into the Memory service."""

    def __init__(self, *, archive: AgentDesignArchive) -> None:
        self._archive = archive

    def checks_against(self, archive: AgentDesignArchive) -> bool:
        """True when provenance is checked against this very archive."""
        return self._archive is archive

    def verify(self, request: ExperiencePublicationRequest) -> bool:
        try:
            reference = derive_experience_reference(
                self._archive,
                candidate_id=request.candidate_version,
                tenant_id=request.scope.tenant_id,
                workspace_id=request.scope.workspace_id,
                task_class=request.task_class,
                domain=request.domain,
            )
        except (ExperienceQualificationError, ValueError, PermissionError, LookupError):
            return False
        claims_no_regression = NO_REGRESSION_FAILURE_MODE in request.failure_modes
        return (
            not (claims_no_regression and reference.harmful)
            and reference.experience_id == request.experience_id
            and reference.evidence_bundle_id == request.provenance_ref
            and reference.evidence_bundle_digest in request.evaluation_refs
        )


def build_default_experience_memory(
    *,
    port: TrustedExperiencePort,
    archive: AgentDesignArchive,
    confidence: float = DEFAULT_LAB_EXPERIENCE_CONFIDENCE,
) -> PortExperienceMemory:
    """The production composition entry: Memory port, never the LAB procedural store."""
    return PortExperienceMemory(port=port, archive=archive, confidence=confidence)
