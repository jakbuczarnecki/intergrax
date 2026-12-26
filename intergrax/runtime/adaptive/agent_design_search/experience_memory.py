# © Artur Czarnecki. All rights reserved.

"""Retention and retrieval of ADAS experience through Memory contracts (AHE-W4-02, -03, -05).

Every retrieved record is untrusted until the ADAS archive corroborates its evidence and the
publication authority confirms its consent is still valid.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.canonical_payload_hash import canonical_json_bytes
from intergrax.memory.contracts.enterprise_memory_record import MemoryProvenance, MemoryRecordSourceType
from intergrax.memory.contracts.procedural_memory import (
    ProceduralMemoryScope,
    ProcedureApplicability,
    ProcedureMemoryCapability,
    ProcedureOutcomeEvidence,
    ProcedureQuery,
    ProcedureRecallContext,
    ProcedureRecord,
    ProcedureTypeRef,
    procedure_id_for_source_memory,
)
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import AdasChangeScope, AgentDesignObjective
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    AdasExperienceReference,
    DenyingExperienceAuthority,
    ExperienceAuthorityPort,
    ExperienceDelta,
    ExperienceError,
    ExperienceOutcome,
    ExperiencePublicationDenied,
    ExperienceQualificationError,
    derive_experience_reference,
)

ADAS_EXPERIENCE_PROCEDURE_TYPE = "adas_harness_experience"
_REF_PREFIX = "adas:"
_RECALL_BOUND = 200


@dataclass(frozen=True, slots=True)
class ExperienceQuery:
    """Applicability controls of one retrieval. No hidden wall clock."""

    tenant_id: str
    workspace_id: str
    task_class: str
    domain: str
    reference_time: datetime
    max_age: timedelta = timedelta(days=30)
    min_confidence: float = 0.5


@dataclass(frozen=True, slots=True)
class ApplicableExperience:
    reference: AdasExperienceReference
    confidence: float


@dataclass(frozen=True, slots=True)
class RejectedExperience:
    procedure_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class ExperienceRecall:
    """Ranked qualified experience. ``truncated`` means counterexamples may be missing."""

    experiences: tuple[ApplicableExperience, ...] = ()
    rejected: tuple[RejectedExperience, ...] = ()
    truncated: bool = False
    reason_code: str = ""  # why the read was refused; empty for an answered read

    @property
    def blocked_deltas(self) -> frozenset[ExperienceDelta]:
        """Changes a harmful counterexample refutes for the whole task class."""
        return frozenset(
            item.reference.delta
            for item in self.experiences
            if item.reference.outcome is ExperienceOutcome.COUNTEREXAMPLE and item.reference.harmful
        )

    @property
    def preferred_deltas(self) -> frozenset[ExperienceDelta]:
        """Changes with a verified improvement nothing contradicts; they are proposed first."""
        return frozenset(item.reference.delta for item in self.experiences if self.supporting(item.reference.delta))

    @property
    def deprioritized_deltas(self) -> frozenset[ExperienceDelta]:
        """Changes that only ever gave no gain; still admissible, proposed after the untried ones."""
        non_improving = frozenset(
            item.reference.delta
            for item in self.experiences
            if item.reference.outcome is ExperienceOutcome.COUNTEREXAMPLE and not item.reference.harmful
        )
        return non_improving - self.blocked_deltas - self.preferred_deltas

    def supporting(self, delta: ExperienceDelta) -> tuple[ApplicableExperience, ...]:
        """Improvements for ``delta``; none while an applicable harmful counterexample contradicts it."""
        if self.truncated or delta in self.blocked_deltas:
            return ()
        return tuple(
            item
            for item in self.experiences
            if item.reference.delta == delta and item.reference.outcome is ExperienceOutcome.VERIFIED_IMPROVEMENT
        )


class AdasExperienceMemory:
    def __init__(
        self,
        *,
        memory: ProcedureMemoryCapability,
        archive: AgentDesignArchive,
        authority: ExperienceAuthorityPort | None = None,
    ) -> None:
        self._memory = memory
        self._archive = archive
        self._authority = authority or DenyingExperienceAuthority()

    def publish(
        self,
        identity: RequestIdentity,
        *,
        objective: AgentDesignObjective,
        candidate_id: str,
        retention: timedelta,
    ) -> AdasExperienceReference:
        """Publish one qualified outcome; the authority consents and Memory governance admits it."""
        scope = _memory_scope(identity, objective.tenant_id, objective.workspace_id)
        if retention <= timedelta(0):
            raise ExperienceError("retention must be positive")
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
        grant = self._authority.authorize_publication(reference)
        if grant is None:
            raise ExperiencePublicationDenied("no authority consent for trusted experience publication")
        # Invariant-scope changes stay applicable across task classes of the same tenant and workspace.
        domain_bound = reference.change_scope is AdasChangeScope.DOMAIN
        observed = reference.observed_at.astimezone(UTC)
        succeeded = reference.outcome is ExperienceOutcome.VERIFIED_IMPROVEMENT
        record = ProcedureRecord(
            procedure_id=procedure_id_for_source_memory(scope, grant.source_memory_id),
            procedure_type=ProcedureTypeRef(ADAS_EXPERIENCE_PROCEDURE_TYPE),
            title=(
                f"{reference.outcome.value}: {reference.delta.surface} "
                f"{reference.delta.prior_value} -> {reference.delta.replacement_value} (LAB evidence only)"
            ),
            source_memory_id=grant.source_memory_id,
            source_memory_revision=grant.source_memory_revision,
            applicability=ProcedureApplicability(
                domains=(reference.domain,) if domain_bound else (),
                task_types=(reference.task_class,) if domain_bound else (),
                valid_from=observed.isoformat(),
                valid_until=(observed + retention).isoformat(),
            ),
            provenance=MemoryProvenance(
                source_type=MemoryRecordSourceType.SYSTEM,
                source_id=reference.evidence_bundle_id,
                run_id=reference.search_run_id,
                actor_user_id=identity.user_id,
            ),
            trust=grant.trust,
            outcome_evidence=ProcedureOutcomeEvidence(
                success_count=int(succeeded),
                failure_count=int(not succeeded),
                evidence_refs=(reference.evidence_bundle_digest,),
            ),
            evidence_refs=(
                f"{_REF_PREFIX}experience:{reference.experience_id}",
                f"{_REF_PREFIX}candidate:{reference.candidate_id}",
                f"{_REF_PREFIX}task_class:{reference.task_class}",
                f"{_REF_PREFIX}domain:{reference.domain}",
            ),
            created_at=observed.isoformat(),
        )
        self._memory.remember_procedure(identity, scope, record)
        return reference

    def recall(self, identity: RequestIdentity, query: ExperienceQuery) -> ExperienceRecall:
        scope = _memory_scope(identity, query.tenant_id, query.workspace_id)
        records = self._memory.recall_procedures(
            identity,
            scope,
            ProcedureQuery(
                procedure_type=ADAS_EXPERIENCE_PROCEDURE_TYPE,
                as_of=query.reference_time,
                limit=_RECALL_BOUND,
            ),
            ProcedureRecallContext(
                domain=query.domain,
                task_type=query.task_class,
                reference_time=query.reference_time,
            ),
        ).procedures
        accepted: dict[str, ApplicableExperience] = {}
        rejected: list[RejectedExperience] = []
        for record in records:
            result = self._qualify_recalled(record, query)
            if isinstance(result, str):
                rejected.append(RejectedExperience(record.procedure_id, result))
            else:
                # Duplicate records of one experience never add weight.
                accepted.setdefault(result.reference.experience_id, result)
        ranked = sorted(
            accepted.values(),
            key=lambda item: (
                -item.confidence,
                -item.reference.observed_at.timestamp(),
                item.reference.experience_id,
            ),
        )
        return ExperienceRecall(
            experiences=tuple(ranked),
            rejected=tuple(rejected),
            truncated=len(records) >= _RECALL_BOUND,
        )

    def forget(self, identity: RequestIdentity, *, tenant_id: str, workspace_id: str, source_memory_id: str) -> int:
        scope = _memory_scope(identity, tenant_id, workspace_id)
        return self._memory.delete_projection_by_source_memory(identity, scope, source_memory_id)

    def _qualify_recalled(self, record: ProcedureRecord, query: ExperienceQuery) -> ApplicableExperience | str:
        refs: dict[str, str] = {}
        for raw in record.evidence_refs:
            if raw.startswith(_REF_PREFIX):
                name, _, value = raw[len(_REF_PREFIX) :].partition(":")
                refs[name] = value
        if record.procedure_type.value != ADAS_EXPERIENCE_PROCEDURE_TYPE or not all(
            refs.get(name) for name in ("experience", "candidate", "task_class", "domain")
        ):
            return "malformed_references"
        try:
            reference = derive_experience_reference(
                self._archive,
                candidate_id=refs["candidate"],
                tenant_id=query.tenant_id,
                workspace_id=query.workspace_id,
                task_class=refs["task_class"],
                domain=refs["domain"],
            )
        except (ExperienceQualificationError, ValueError, PermissionError, LookupError):
            return "uncorroborated_evidence"
        if reference.experience_id != refs["experience"]:
            return "identity_mismatch"
        if not self._authority.is_publication_valid(
            experience_id=reference.experience_id, source_memory_id=record.source_memory_id
        ):
            return "no_authority_consent"
        if reference.change_scope is AdasChangeScope.DOMAIN and (
            reference.task_class != query.task_class or reference.domain != query.domain
        ):
            return "not_applicable"
        age = query.reference_time - reference.observed_at
        if age < timedelta(0) or age > query.max_age:
            return "stale_or_future"
        confidence = record.trust.confidence
        if confidence is None or not confidence >= query.min_confidence:
            return "low_confidence"
        return ApplicableExperience(reference=reference, confidence=confidence)


def _memory_scope(identity: RequestIdentity, tenant_id: str, workspace_id: str) -> ProceduralMemoryScope:
    if identity.tenant_id != tenant_id:
        raise ExperienceError("identity tenant does not match the experience scope")
    if not workspace_id.strip():
        raise ExperienceError("workspace scope is required")
    # Memory's governed projection identity is user-scoped; ADAS does not widen it to the workspace.
    user_id = (identity.user_id or "").strip()
    if not user_id:
        raise ExperienceError("user scope is required by the Memory projection identity")
    return ProceduralMemoryScope(tenant_id=tenant_id, user_id=user_id, workspace_id=workspace_id)
