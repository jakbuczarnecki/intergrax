# © Artur Czarnecki. All rights reserved.

"""ADAS side of the Memory-owned trusted experience port (AHS-XP-03).

ADAS keeps references only. Publication and retrieval go through ``TrustedExperiencePort``; a
deleted or legal-held experience is absent from retrieval because Memory no longer returns it.
"""

from __future__ import annotations

from datetime import timedelta

from intergrax.memory.contracts.trusted_experience import (
    ExperienceOutcomeKind,
    ExperiencePublicationRequest,
    ExperienceReference,
    ExperienceRetrievalQuery,
    ExperienceScope,
    TrustedExperiencePort,
)
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    AdasExperienceReference,
    ExperienceOutcome,
)

_OUTCOME = {
    ExperienceOutcome.VERIFIED_IMPROVEMENT: ExperienceOutcomeKind.VERIFIED_IMPROVEMENT,
    ExperienceOutcome.COUNTEREXAMPLE: ExperienceOutcomeKind.COUNTEREXAMPLE,
}


class MemoryExperienceGateway:
    def __init__(self, port: TrustedExperiencePort) -> None:
        self._port = port

    def publish(
        self,
        reference: AdasExperienceReference,
        *,
        publisher_id: str,
        confidence: float,
        retention: timedelta,
        baseline_version: str,
        candidate_version: str,
    ) -> str:
        """Publish through Memory; returns the authorization id. Raises when Memory refuses."""
        request = ExperiencePublicationRequest(
            scope=ExperienceScope(reference.tenant_id, reference.workspace_id),
            publisher_id=publisher_id,
            experience_id=reference.experience_id,
            task_class=reference.task_class,
            domain=reference.domain,
            baseline_version=baseline_version,
            candidate_version=candidate_version,
            change_summary=(
                f"{reference.delta.surface}: {reference.delta.prior_value} -> {reference.delta.replacement_value}"
            ),
            applicable_conditions=(f"task_class={reference.task_class}", f"domain={reference.domain}"),
            outcome=_OUTCOME[reference.outcome],
            evaluation_refs=(reference.evidence_bundle_digest,),
            failure_modes=(),
            provenance_ref=reference.evidence_bundle_id,
            observed_at=reference.observed_at,
            confidence=confidence,
            limitations=("LAB evidence only",),
            retention=retention,
        )
        return self._port.publish(request).authorization_id

    def retrieve(self, query: ExperienceRetrievalQuery) -> tuple[ExperienceReference, ...]:
        return self._port.retrieve(query)
