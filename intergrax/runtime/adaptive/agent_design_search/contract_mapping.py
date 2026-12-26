# © Artur Czarnecki. All rights reserved.

"""Mapping between the public consumer contracts and the ADAS owner types (AHS-W8-01).

Field translation only: validation, selection, recall and promotion stay where they are.
"""

from __future__ import annotations

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.runtime.adaptive.agent_design_search.consumer_contracts import (
    AdasCandidateOutcome,
    AdasExperienceItem,
    AdasExperienceRequest,
    AdasExperienceResult,
    AdasPromotionProposal,
    AdasPromotionStage,
    AdasSearchRequest,
    AdasSearchResult,
    AdasSelectionOutcome,
    ConsumerContractError,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    AgentDesignSearchRun,
    BaselineConfigurationRef,
    SearchSelectionOutcome,
    W2AgentDesignObjective,
    W2AggregateResourceLimits,
)
from intergrax.runtime.adaptive.agent_design_search.experience_memory import (
    AdasExperienceMemory,
    ExperienceQuery,
    ExperienceRecall,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    AgentCandidatePromotionRequest,
    PromotionStage,
)
from intergrax.runtime.adaptive.agent_design_search.w2_store import W2SearchResult


def to_w2_objective(
    request: AdasSearchRequest, *, envelope: AdasOperationalEnvelope, baseline: BaselineConfigurationRef
) -> W2AgentDesignObjective:
    """Called by the composition root, which supplies the admitted envelope and baseline."""
    if baseline.baseline_version_id != request.baseline_version_id:
        raise ConsumerContractError("the admitted baseline is not the requested one")
    limits: dict[str, object] = {
        "aggregate_token_allowance": request.aggregate_token_allowance,
        "aggregate_monetary_allowance": request.aggregate_monetary_allowance,
        "deadline_at": request.deadline_at,
    }
    if request.max_candidates is not None:
        limits["max_candidates"] = request.max_candidates
    values: dict[str, object] = request.model_dump(
        include={
            "objective_id",
            "tenant_id",
            "workspace_id",
            "application_id",
            "task_class",
            "target_capability",
            "goal_summary",
            "success_metric",
            "dataset_id",
            "dataset_content_digest",
            "acceptance_criteria_ref",
            "created_by",
            "created_at",
        }
    )
    for name in ("admitted_configuration_surface", "min_utility_delta"):
        value = getattr(request, name)
        if value is not None:
            values[name] = value
    values["envelope"] = envelope
    values["baseline"] = baseline
    values["aggregate_limits"] = W2AggregateResourceLimits.model_validate(limits)
    return W2AgentDesignObjective.model_validate(values)


def _outcome(value: SearchSelectionOutcome | None) -> AdasSelectionOutcome | None:
    return None if value is None else AdasSelectionOutcome(value.value)


def from_w2_result(result: W2SearchResult) -> AdasSearchResult:
    """Also serves rows stored before contract versioning: the W2 store reads them first."""
    return AdasSearchResult(
        tenant_id=result.tenant_id,
        workspace_id=result.workspace_id,
        search_run_id=result.search_run_id,
        objective_id=result.objective_id,
        status=result.status,
        selection_outcome=_outcome(result.selection_outcome),
        selected_candidate_id=result.selected_candidate_id,
        stop_reason=result.stop_reason,
        candidates=tuple(
            AdasCandidateOutcome(
                candidate_id=item.candidate_id,
                configuration_digest=item.configuration_digest,
                selection_outcome=_outcome(item.outcome),
                utility_delta=item.utility_delta,
                composite=item.composite,
            )
            for item in result.candidates
        ),
        execution_ids=result.execution_ids,
        tokens_consumed=result.resource_accounting.tokens_consumed,
        monetary_consumed=result.resource_accounting.monetary_consumed,
    )


def from_search_run(run: AgentDesignSearchRun) -> AdasSearchResult:
    """A W1 run records no selected candidate identity, so none is inferred."""
    return AdasSearchResult(
        tenant_id=run.tenant_id,
        workspace_id=run.workspace_id,
        search_run_id=run.search_run_id,
        objective_id=run.objective_id,
        status=run.status,
        selection_outcome=_outcome(run.selection_outcome),
        stop_reason=run.stop_reason,
        candidates=tuple(AdasCandidateOutcome(candidate_id=item) for item in run.generated_candidate_ids),
        execution_ids=tuple(ref for ref in (run.baseline_execution_ref, run.candidate_execution_ref) if ref),
        tokens_consumed=run.resource_accounting.tokens_consumed,
        monetary_consumed=run.resource_accounting.monetary_consumed,
    )


def to_experience_query(request: AdasExperienceRequest) -> ExperienceQuery:
    optional = {name: getattr(request, name) for name in ("max_age", "min_confidence")}
    return ExperienceQuery(
        tenant_id=request.tenant_id,
        workspace_id=request.workspace_id,
        task_class=request.task_class,
        domain=request.domain,
        reference_time=request.reference_time,
        **{name: value for name, value in optional.items() if value is not None},
    )


def from_recall(request: AdasExperienceRequest, recall: ExperienceRecall) -> AdasExperienceResult:
    scope = (request.tenant_id, request.workspace_id)
    items = []
    for item in recall.experiences:
        reference = item.reference
        if (reference.tenant_id, reference.workspace_id) != scope:
            raise ConsumerContractError("recalled experience belongs to another scope")
        items.append(
            AdasExperienceItem(
                experience_id=reference.experience_id,
                candidate_id=reference.candidate_id,
                outcome=reference.outcome.value,
                surface=reference.delta.surface,
                prior_value=reference.delta.prior_value,
                replacement_value=reference.delta.replacement_value,
                change_scope=reference.change_scope.value,
                evidence_bundle_id=reference.evidence_bundle_id,
                evidence_bundle_digest=reference.evidence_bundle_digest,
                confidence=item.confidence,
                observed_at=reference.observed_at,
                task_class=reference.task_class,
                domain=reference.domain,
            )
        )
    return AdasExperienceResult(
        tenant_id=request.tenant_id,
        workspace_id=request.workspace_id,
        items=tuple(items),
        rejected_reasons=tuple(item.reason for item in recall.rejected),
        truncated=recall.truncated,
    )


def retrieve_experience(
    memory: AdasExperienceMemory, identity: RequestIdentity, request: AdasExperienceRequest
) -> AdasExperienceResult:
    return from_recall(request, memory.recall(identity, to_experience_query(request)))


def from_promotion_request(request: AgentCandidatePromotionRequest) -> AdasPromotionProposal:
    values = request.model_dump(exclude={"stage"})
    return AdasPromotionProposal(
        proposal_id=request.operation_id, stage=AdasPromotionStage(request.stage.value), **values
    )


def to_promotion_request(proposal: AdasPromotionProposal) -> AgentCandidatePromotionRequest:
    """Refuse a proposal whose identity no longer matches its content."""
    values = proposal.model_dump(exclude={"contract_version", "authorizes_promotion", "proposal_id", "stage"})
    request = AgentCandidatePromotionRequest(stage=PromotionStage(proposal.stage.value), **values)
    if request.operation_id != proposal.proposal_id:
        raise ConsumerContractError("the proposal identity does not match its content")
    return request
