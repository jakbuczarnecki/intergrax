# © Artur Czarnecki. All rights reserved.

"""AHE evidence references for Intergrax Intelligence II-W7-01..06 (AHE-W8-02).

References are re-read from the scoped archive and promotion journal where those hold them. The map
states what was supplied; Intelligence keeps its wiring and acceptance. A row without measured W7
evidence under an approved protocol keeps that gap, so it is never reported as fully supplied.
"""

from __future__ import annotations

from collections.abc import Sequence

from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.consumer_contracts import (
    AdasExperienceResult,
    ConsumerContractError,
    EvidenceSupply,
    IntelligenceEvidenceMap,
    IntelligencePackage,
    IntelligencePackageEvidence,
    W7EvidenceReference,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    SearchSelectionOutcome,
    W1TerminalEvidenceOutcome,
    evidence_bundle_id_for_candidate,
    verify_evidence_bundle_digest,
)
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    ExperienceOutcome,
    derive_experience_reference,
)
from intergrax.runtime.adaptive.agent_design_search.experience_memory import ExperienceRecall
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionOperation,
    PromotionOperationState,
    PromotionStage,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_journal import PromotionOperationJournal
from intergrax.runtime.adaptive.agent_design_search.resource_economics import AdasResourceRecommendation

_LIMITATIONS = (
    "resource recommendations carry no scope; their tenant binding is asserted by the caller",
    "recalled experience is checked against the archive, not that a memory retrieval produced it",
    "durability of the supplied promotion journal and experience memory is not verified here",
    "the W7 evidence class is the dossier producer's claim",
    "one W7 dossier is cited on every row; it does not say which measurement supports which package",
)


def _outcome_reference(archive: AgentDesignArchive, candidate_id: str, tenant_id: str, workspace_id: str) -> str:
    bundle = archive.get_sealed_evidence_bundle(
        evidence_bundle_id_for_candidate(candidate_id), tenant_id=tenant_id, workspace_id=workspace_id
    )
    if bundle is None or not bundle.sealed or bundle.candidate_id != candidate_id:
        raise ConsumerContractError(f"no sealed evidence bundle in this scope for {candidate_id}")
    verify_evidence_bundle_digest(bundle)
    if bundle.terminal_evidence_outcome is not W1TerminalEvidenceOutcome.EVALUATION_COMPLETE or (
        bundle.selection_outcome
        not in (SearchSelectionOutcome.SELECT_CANDIDATE, SearchSelectionOutcome.RETAIN_BASELINE)
    ):
        raise ConsumerContractError(f"evidence of {candidate_id} is not a verified outcome")
    return f"evidence_bundle:{bundle.bundle_id}:{bundle.bundle_digest}"


def _experience_claims(
    recall: ExperienceRecall | None, experience: AdasExperienceResult | None, tenant_id: str, workspace_id: str
) -> tuple[tuple[str, str, str, str], ...]:
    """(experience id, candidate id, task class, domain) of one retrieval, in either of its two forms."""
    if recall is not None and experience is not None:
        raise ConsumerContractError("supply one retrieval: recall or experience")
    foreign = ConsumerContractError("recalled experience belongs to another scope")
    scope = (tenant_id, workspace_id)
    claims: list[tuple[str, str, str, str]] = []
    if recall is not None:
        for recalled in recall.experiences:
            reference = recalled.reference
            if (reference.tenant_id, reference.workspace_id) != scope:
                raise foreign
            claims.append((reference.experience_id, reference.candidate_id, reference.task_class, reference.domain))
    if experience is not None:
        if (experience.tenant_id, experience.workspace_id) != scope:
            raise foreign
        for item in experience.items:
            if item.task_class is None or item.domain is None:
                raise ConsumerContractError("experience item names no task class and domain")
            claims.append((item.experience_id, item.candidate_id, item.task_class, item.domain))
    return tuple(claims)


def _pattern_references(
    archive: AgentDesignArchive,
    claims: Sequence[tuple[str, str, str, str]],
    tenant_id: str,
    workspace_id: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(retrieved experience, validated improvement patterns), each re-derived from the archive."""
    retrieved: list[str] = []
    patterns: list[str] = []
    for experience_id, candidate_id, task_class, domain in claims:
        derived = derive_experience_reference(
            archive,
            candidate_id=candidate_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            task_class=task_class,
            domain=domain,
        )
        if derived.experience_id != experience_id:
            raise ConsumerContractError("recalled experience does not match the archive")
        name = f"experience:{experience_id}"
        retrieved.append(name)
        if derived.outcome is ExperienceOutcome.VERIFIED_IMPROVEMENT:
            patterns.append(name)
    return tuple(retrieved), tuple(patterns)


def _committed_operations(
    journal: PromotionOperationJournal | None, operation_ids: Sequence[str], tenant_id: str, workspace_id: str
) -> tuple[PromotionOperation, ...]:
    if operation_ids and journal is None:
        raise ConsumerContractError("operation ids need a promotion journal")
    operations = []
    for operation_id in operation_ids:
        assert journal is not None
        operation = journal.get(operation_id, tenant_id=tenant_id, workspace_id=workspace_id)
        if operation is None or operation.state is not PromotionOperationState.COMMITTED:
            raise ConsumerContractError(f"no committed operation in this scope: {operation_id}")
        operations.append(operation)
    return tuple(operations)


def _recommendation_reference(recommendation: AdasResourceRecommendation) -> str:
    payload = {
        "model_ref": recommendation.model_ref,
        "tool_ids": sorted(recommendation.tool_ids or ()),
        "execution_ids": list(recommendation.evidence_execution_ids),
        "success_rate": recommendation.success_rate,
        "cost_per_verified_success": recommendation.cost_per_verified_success,
    }
    return f"recommendation:{stable_payload_hash(payload)}"


def _evidence_backed(recommendation: AdasResourceRecommendation) -> bool:
    measured = (recommendation.model_ref, recommendation.success_rate, recommendation.cost_per_verified_success)
    return (
        recommendation.abstain_reason is None
        and bool(recommendation.evidence_execution_ids)
        and all(value is not None for value in measured)
    )


_W7_GAP = "w7_measured_evidence_under_approved_protocol"


def _entry(
    package: IntelligencePackage, references: Sequence[str], gaps: Sequence[str], w7: W7EvidenceReference | None
) -> IntelligencePackageEvidence:
    """The W7 citation never counts as the row's own evidence; without a measured one the row stays open."""
    cited = () if w7 is None else (f"w7_dossier:{w7.protocol_digest}:{w7.evidence_digest}",)
    if w7 is None or not w7.measured:
        gaps = (*gaps, _W7_GAP)
    if not references:
        supply = EvidenceSupply.MISSING
    else:
        supply = EvidenceSupply.PARTIAL if gaps else EvidenceSupply.SUPPLIED
    return IntelligencePackageEvidence(
        package=package, supply=supply, references=tuple(references), gaps=tuple(gaps), w7_evidence=cited
    )


def map_intelligence_evidence(
    *,
    archive: AgentDesignArchive,
    tenant_id: str,
    workspace_id: str,
    candidate_ids: Sequence[str] = (),
    recall: ExperienceRecall | None = None,
    experience: AdasExperienceResult | None = None,
    recommendations: Sequence[AdasResourceRecommendation] = (),
    journal: PromotionOperationJournal | None = None,
    operation_ids: Sequence[str] = (),
    w7: W7EvidenceReference | None = None,
) -> IntelligenceEvidenceMap:
    """Build the II-W7 map; named evidence that cannot be verified raises instead of being dropped."""
    if w7 is not None and w7.tenant_id != tenant_id:
        raise ConsumerContractError("W7 evidence belongs to another tenant")
    outcomes = tuple(_outcome_reference(archive, item, tenant_id, workspace_id) for item in candidate_ids)
    claims = _experience_claims(recall, experience, tenant_id, workspace_id)
    retrieved, patterns = _pattern_references(archive, claims, tenant_id, workspace_id)
    advised = tuple(_recommendation_reference(item) for item in recommendations if _evidence_backed(item))
    operations = _committed_operations(journal, operation_ids, tenant_id, workspace_id)
    governed = tuple(f"promotion_operation:{item.operation_id}" for item in operations)

    experiment_references = list(governed)
    experiment_gaps = []
    activations = {
        item.operation_id
        for item in operations
        if item.rollback_of is None and item.request.stage is PromotionStage.PRODUCTION
    }
    if not activations:
        experiment_gaps.append("promotion_evidence")
    if not any(item.rollback_of in activations for item in operations):
        experiment_gaps.append("rollback_evidence")

    def missing(references: Sequence[str], gap: str) -> tuple[str, ...]:
        return () if references else (gap,)

    packages = (
        _entry(IntelligencePackage.II_W7_01, outcomes, missing(outcomes, "verified_outcome"), w7),
        # The map takes no composition input, so patterns never cover composition evidence.
        _entry(
            IntelligencePackage.II_W7_02,
            patterns,
            (*missing(patterns, "validated_pattern"), "composition_evidence_not_mapped"),
            w7,
        ),
        _entry(IntelligencePackage.II_W7_03, retrieved, missing(retrieved, "retrieved_experience"), w7),
        _entry(IntelligencePackage.II_W7_04, advised, missing(advised, "evidence_backed_recommendation"), w7),
        _entry(IntelligencePackage.II_W7_05, governed, missing(governed, "committed_operation"), w7),
        _entry(IntelligencePackage.II_W7_06, experiment_references, experiment_gaps, w7),
    )
    return IntelligenceEvidenceMap(
        tenant_id=tenant_id, workspace_id=workspace_id, packages=packages, limitations=_LIMITATIONS
    )
