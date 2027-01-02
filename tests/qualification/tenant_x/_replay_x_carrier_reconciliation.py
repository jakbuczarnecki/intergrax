# © Artur Czarnecki. All rights reserved.

"""TENANT-X replay-head carrier reconciliation @ ROADMAP-REPLAY-X L2 corrective wave."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from typing import Final

from tests.qualification.tenant_x._inventory import raw_discovery_candidates

TENANT_X_FINAL_IMMUTABLE_CARRIER_TOTAL: Final[int] = 800
# Re-pinned once by T-IGX-041-I (PDC-X P7): 800 + 19 (REPLAY_DELTA_CLASS_FIELD_SURFACE_IDS)
# + 33 (REPLAY_P7_ADDED_CLASSIFICATION) - 3 (REPLAY_P7_REMOVED_SURFACE_IDS). Was 819.
# Re-pinned T-IGX-051-A Part I @ W3 (PT-WF E4): +2 experiment registry carriers -> 839.
# Re-pinned T-IGX-051-A amendment E1 (RWD19-01 (a)): +10 ADAS carriers of T-IGX-093-A/D -> 849.
# Re-pinned AFS-W3-18: +26 carriers (24 ADAS, AsyncTaskHandle, RuntimeEventView) -> 875.
# Re-pinned AFS-W3-18 (KR-37): +4 provider-invocation and delegated-execution carriers -> 880.
# Re-pinned AFS-W3-18 (delegated correlation): +1 query carrier -> 881.
# Re-pinned AFS-W2-08-P61: +6 AHS-XP carriers (#1789, #1792, #1793, #1794, #1796, #1837) -> 887.
# Re-pinned AFS-W3-22-P22: +1 ActivationOperation carrier (AHS-XP-06, #1877) -> 888.
# Re-pinned AFS-W3-22-P27: +2 ADAS carriers (SearchEvaluation #1967, SelectionReport) -> 890. Interim: the default
# tenant removal may move it; the final value belongs to the S re-pin procedure.
# Re-pinned AFS-W7-05-P11: +1 KafkaEnvelope carrier (b5d07fabfb) -> 891.
# Re-pinned AHS-W6-06: +13 ADAS carriers of the joined Adaptive Harness packages -> 904.
# Re-pinned AHS-W6-06: +3 ADAS carriers (data lifecycle event and report, shadow run record) -> 907.
# Re-pinned AHS-W8-05: +1 ADAS carrier (data authorization of AHS-W6-06, 3bd9b6b078) -> 908.
TENANT_X_REPLAY_HEAD_CARRIER_TOTAL: Final[int] = 908
# Net delta of the pin against TENANT-X-FINAL: 19 classified at ROADMAP-REPLAY-X plus the P7 net (+56).
TENANT_X_REPLAY_CARRIER_DELTA: Final[int] = TENANT_X_REPLAY_HEAD_CARRIER_TOTAL - TENANT_X_FINAL_IMMUTABLE_CARRIER_TOTAL

# Surfaces introduced after TENANT-X-FINAL evidence @ 5ccb72f… (prod-effective tenant_id carriers).
REPLAY_DELTA_CLASS_FIELD_SURFACE_IDS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/applications/_shared/mcp_harness_principal.py::McpRunAgentIdentityResolution.tenant_id::class.field.tenant",
        "intergrax/contracts/certified_owner_loss_evidence.py::ExternalOperationOwnershipEpochV1.tenant_id::class.field.tenant",
        "intergrax/contracts/external_operation_identity.py::ExternalOperationIdentity.tenant_id::class.field.tenant",
        "intergrax/contracts/governance/history_continuity.py::ContinuityHead.tenant_id::class.field.tenant",
        "intergrax/contracts/governance/history_continuity.py::ContinuityScope.tenant_id::class.field.tenant",
        "intergrax/contracts/governed_external_work_create_follow_on.py::GovernedExternalWorkCreateFollowOnRecordV1.tenant_id::class.field.tenant",
        "intergrax/contracts/idempotency_store.py::InvocationClaim.tenant_id::class.field.tenant",
        "intergrax/contracts/sanctioned_external_work_operation.py::SanctionedExternalWorkAcceptQuoteRequest.tenant_id::class.field.tenant",
        "intergrax/contracts/sanctioned_external_work_operation.py::SanctionedExternalWorkCancelRequest.tenant_id::class.field.tenant",
        "intergrax/contracts/sanctioned_external_work_operation.py::SanctionedExternalWorkCreateRequest.tenant_id::class.field.tenant",
        "intergrax/contracts/tools/tool_invocation_wiring_resolution.py::ToolInvocationContext.tenant_id::class.field.tenant",
        "intergrax/contracts/worker_execution_commit_authority_loss_decision.py::WorkerExecutionCommitAuthorityLossDecisionV1.tenant_id::class.field.tenant",
        "intergrax/contracts/worker_execution_ownership_revocation.py::WorkerExecutionOwnershipRevocationAuthorizationV1.tenant_id::class.field.tenant",
        "intergrax/contracts/worker_execution_ownership_revocation.py::WorkerExecutionOwnershipRevocationV1.tenant_id::class.field.tenant",
        "intergrax/runtime/governance/continuity_providers/primary_register.py::HeadRecord.tenant_id::class.field.tenant",
        "intergrax/runtime/governance/continuity_providers/primary_register.py::TransitionRecord.tenant_id::class.field.tenant",
        "intergrax/runtime/governance/continuity_providers/witness_log.py::WitnessView.tenant_id::class.field.tenant",
        "intergrax/runtime/governance/local_history_continuity.py::_PreparedTransition.tenant_id::class.field.tenant",
        "intergrax/runtime/governance/offline_history_continuity.py::_Command.tenant_id::class.field.tenant",
    }
)


# --- T-IGX-041-I (PDC-X P7): carriers added and removed after the pin commit 91649e5d8 ---------------
# Closed role vocabulary of the classification below.
REPLAY_P7_ROLE_TENANT_SCOPED: Final[str] = "TENANT_SCOPED"  # owning tenant of the record or request; an isolation input
REPLAY_P7_ROLE_TENANT_FREE: Final[str] = "TENANT_FREE"  # explicitly not an isolation input (a reason is mandatory)
REPLAY_P7_ROLES: Final[frozenset[str]] = frozenset({REPLAY_P7_ROLE_TENANT_SCOPED, REPLAY_P7_ROLE_TENANT_FREE})

_S: Final[str] = REPLAY_P7_ROLE_TENANT_SCOPED
_SUFFIX: Final[str] = ".tenant_id::class.field.tenant"

# surface_id -> (role, reason). Reasons come from reading each class; the classifier inventory values
# (family, requirement) are not changed here.
REPLAY_P7_ADDED_CLASSIFICATION: Final[Mapping[str, tuple[str, str]]] = {
    "intergrax/applications/_shared/evaluation_wiring.py::ApplicationEvaluationWiring" + _SUFFIX: (
        _S,
        "Optional tenant (str | None) the Tier-3 evaluation wiring is bound to: "
        "wire_application_evaluation(tenant_id=...) binds the registry to it; None keeps the legacy unscoped registry.",
    ),
    "intergrax/contracts/artifact_ref.py::ArtifactScope" + _SUFFIX: (
        _S,
        "Required non-empty owning tenant of an artifact scope (tenant and optional workspace).",
    ),
    "intergrax/contracts/evaluation_contracts.py::EvalComparison" + _SUFFIX: (
        _S,
        "Required owning tenant of an advisory baseline-vs-candidate comparison record.",
    ),
    "intergrax/contracts/evaluation_contracts.py::EvalRun" + _SUFFIX: (
        _S,
        "Required owning tenant of one evaluation run record.",
    ),
    "intergrax/eval/typed_run.py::EvalRunProvenance" + _SUFFIX: (
        _S,
        "Required tenant among the pinned inputs of an evaluation run (frozen dataclass).",
    ),
    "intergrax/memory/retention_sweep.py::MemoryRetentionSweepOutput" + _SUFFIX: (
        _S,
        "Required tenant of the memory retention sweep whose counters the output reports.",
    ),
    "intergrax/memory/retention_sweep.py::MemoryRetentionSweepPayload" + _SUFFIX: (
        _S,
        "Required tenant of the sweep request in the background-task wire payload; the payload carries no authority "
        "(identity is resolved), so the field names the tenant to sweep and is not a trust root.",
    ),
    "intergrax/memory/retention_sweep.py::MemoryRetentionSweepReport" + _SUFFIX: (
        _S,
        "Required tenant of one memory retention sweep outcome (ids only, never memory content).",
    ),
    "intergrax/runtime/architecture/online_evaluation_registry.py::TenantOnlineEvaluationObservation" + _SUFFIX: (
        _S,
        "Optional tenant of an online evaluation observation: None only for legacy untenanted records, and a "
        "non-None value must be non-blank.",
    ),
    "intergrax/runtime/long_running/recurrence.py::RecurrenceRule" + _SUFFIX: (
        _S,
        "Required tenant of the paused task the recurrence rule targets (one task_id and resume_token).",
    ),
    "intergrax/runtime/nexus/artifacts/context_reference.py::ArtifactReferenceToken" + _SUFFIX: (
        _S,
        "Required tenant of the artifact version the self-verifying reference token points to.",
    ),
    "intergrax/runtime/nexus/artifacts/governed_access.py::ArtifactReadRequest" + _SUFFIX: (
        _S,
        "Required tenant of a governed artifact read request.",
    ),
    "intergrax/runtime/nexus/artifacts/governed_access.py::GovernedDownloadGrant" + _SUFFIX: (
        _S,
        "Required tenant a governed download grant was issued for (together with its artifact_id).",
    ),
    "intergrax/runtime/nexus/artifacts/retention.py::ArtifactRetentionSweepOutput" + _SUFFIX: (
        _S,
        "Required tenant of the artifact retention sweep whose result the output reports.",
    ),
    "intergrax/runtime/nexus/artifacts/retention.py::RetentionSweepReport" + _SUFFIX: (
        _S,
        "Required tenant of one artifact retention sweep report.",
    ),
    "intergrax/tools/registry/wiring.py::ToolWiringContext" + _SUFFIX: (
        _S,
        "Optional tenant the host tool wiring supplies to bind scoped storage object keys; "
        "absent keeps legacy unscoped keys.",
    ),
    "intergrax/tools/registry/wiring.py::StorageAccessAuditEvent" + _SUFFIX: (
        _S,
        "Required tenant of a raw storage or workspace tool audit record "
        "(logical key SHA-256 only, never key or object body).",
    ),
    "intergrax/runtime/architecture/online_evaluation_models.py::OnlineEvaluationObservation" + _SUFFIX: (
        _S,
        "Optional owning tenant on the base online evaluation observation; "
        "None keeps legacy records and non-blank values are required.",
    ),
    "intergrax/rag/governance/embedding_version_policy.py::ReindexQueueRequest" + _SUFFIX: (
        _S,
        "Optional tenant a stale-index reindex request is scoped to; tenant-scoped hooks refuse cross-tenant dispatch.",
    ),
    "intergrax/rag/governance/embedding_version_policy.py::_RegisteredReindexHook" + _SUFFIX: (
        _S,
        "Optional tenant a registered reindex queue hook is limited to; "
        "None preserves the legacy global hook registration path.",
    ),
    "intergrax/contracts/agent_run.py::RequestIdentity" + _SUFFIX: (
        _S,
        "Required non-empty owning tenant of the authenticated run request identity on ACP step/state contracts.",
    ),
    "intergrax/experiments/models.py::ExperimentRecord" + _SUFFIX: (
        _S,
        "Required owning tenant of a persisted experiment registry row (tenant-scoped store and API).",
    ),
    "intergrax/experiments/models.py::RegisterExperimentRequest" + _SUFFIX: (
        _S,
        "Required tenant on experiment registration; foreign metadata tenant must match harness binding (PT-WF E4).",
    ),
    "intergrax/runtime/adaptive/agent_design_search/contracts.py::AdasOperationalEnvelope" + _SUFFIX: (
        _S,
        "Required, validated tenant of the operational envelope; objective, search run and candidate record "
        "reject an envelope of another tenant, and archive reads check it.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/contracts.py::AgentDesignObjective" + _SUFFIX: (
        _S,
        "Owning tenant of a design objective; must equal the envelope tenant.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/contracts.py::AgentDesignSearchRun" + _SUFFIX: (
        _S,
        "Owning tenant of a search run; envelope tenant and workspace must match.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/contracts.py::AgentCandidateDraft" + _SUFFIX: (
        _S,
        "Required owning tenant of a candidate before it is archived.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/contracts.py::AgentCandidateRecord" + _SUFFIX: (
        _S,
        "Owning tenant of an archived candidate; archive read scope, parent lineage and stop evidence are "
        "checked against it.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/contracts.py::AgentCandidateEvidenceBundle" + _SUFFIX: (
        _S,
        "Owning tenant of an evidence bundle; records and the archive scope must match it.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/contracts.py::AdasW1LabStopEvidence" + _SUFFIX: (
        _S,
        'Tenant of terminal stop evidence; a mismatch with the candidate record raises "stop evidence scope mismatch".',
    ),
    "intergrax/runtime/adaptive/agent_design_search/contracts.py::AdasW1SelectionAccountingEvidence" + _SUFFIX: (
        _S,
        'Tenant of the frozen selection accounting; checked against the candidate record ("accounting '
        'evidence scope mismatch").',
    ),
    "intergrax/runtime/adaptive/agent_design_search/contracts.py::AdasW1BaselineRetentionProvenance" + _SUFFIX: (
        _S,
        'Tenant of baseline evaluation provenance; checked against the record ("baseline provenance scope mismatch").',
    ),
    "intergrax/runtime/adaptive/agent_design_search/experiment_bridge.py::AdasRootExecutionRequest" + _SUFFIX: (
        _S,
        "Required tenant of the governed root execution request issued by the search controller. This "
        "dataclass has no validator of its own. The search controller fills it from objective.tenant_id "
        "(search_controller.py:71, :112-113, :212-213) and passes that value as authoritative_tenant_id to "
        "the static gate (:77, :167), which rejects a foreign baseline record or draft (static_gate.py:73, "
        ":130); the controller stops on a failed baseline check (:81) and handles a failed draft gate at "
        ":169. The controller has no tenant comparison of its own.",
    ),
    "intergrax/applications/_shared/async_task_dispatch.py::AsyncTaskHandle" + _SUFFIX: (
        _S,
        "Optional (None allowed) tenant of an async task handle; the status route compares it with the caller.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/archive.py::AgentCandidateDeploymentState" + _SUFFIX: (
        _S,
        "Tenant of a candidate deployment state record in the ADAS archive; bound to the archive scope.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/blinded_comparison.py::BlindedSubmission" + _SUFFIX: (
        _S,
        "Tenant of a blinded comparison submission; part of the comparison scope.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/candidate_selection.py::SelectionDecision" + _SUFFIX: (
        _S,
        "Tenant of a candidate selection decision; part of the selection record scope.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/composition.py::W2CompositeCandidate" + _SUFFIX: (
        _S,
        "Tenant of a composite candidate; bound to the composing objective.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/consumer_contracts.py::IntelligenceEvidenceMap" + _SUFFIX: (
        _S,
        "Tenant of the intelligence evidence map handed to a consumer; scope of the evidence.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/consumer_contracts.py::ScenarioDesignAdvice" + _SUFFIX: (
        _S,
        "Tenant of a scenario design advice record; scope of the advice.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/consumer_contracts.py::ScenarioDesignRequest" + _SUFFIX: (
        _S,
        "Required tenant of a scenario design request.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/consumer_contracts.py::W7EvidenceReference" + _SUFFIX: (
        _S,
        "Tenant of a W7 evidence reference; scope of the referenced evidence.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/contracts.py::AdasDomainBinding" + _SUFFIX: (
        _S,
        "Tenant of the ADAS domain binding; isolation input of the domain scope.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/contracts.py::W2AgentCandidateDraft" + _SUFFIX: (
        _S,
        "Tenant of a candidate draft; checked against the objective tenant by the static gate.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/contracts.py::W2AgentDesignObjective" + _SUFFIX: (
        _S,
        "Owning tenant of the design objective; the authoritative tenant of the search.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/events.py::AgentDesignEvent" + _SUFFIX: (
        _S,
        "Tenant stamped on an agent design event so the event cannot establish truth for another tenant (FRZ-TEN-07).",
    ),
    "intergrax/runtime/adaptive/agent_design_search/experience_contracts.py::AdasExperienceReference" + _SUFFIX: (
        _S,
        "Tenant of an experience reference; scope of the stored experience.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/experience_memory.py::ExperienceQuery" + _SUFFIX: (
        _S,
        "Tenant of an experience query; the memory lookup is scoped to it.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/experiment_budget.py::AdasExperimentScope" + _SUFFIX: (
        _S,
        "Tenant of the experiment budget scope.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/hooks.py::AgentDesignContext" + _SUFFIX: (
        _S,
        "Tenant of the hook context passed to design hooks.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/promotion_contracts.py::AgentCandidatePromotionRequest" + _SUFFIX: (
        _S,
        "Required tenant of a promotion request.",
    ),
    "intergrax/runtime/adaptive/promotion_authority.py::CandidatePromotionSubmission" + _SUFFIX: (
        _S,
        "Required non-empty tenant of a candidate promotion submission (AHS-W6-01); it is part of the approval "
        "scope, and the version, pointers and recorded canary allocation are checked against it.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/promotion_contracts.py::PromotionEvidenceAttestation" + _SUFFIX: (
        _S,
        "Tenant of a promotion evidence attestation; checked against the request.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/promotion_owner_adapters.py::_Bound" + _SUFFIX: (
        _S,
        "Tenant of the bound owner adapter scope (tenant, workspace, candidate).",
    ),
    "intergrax/runtime/adaptive/agent_design_search/promotion_registration.py::AgentActiveRegistration" + _SUFFIX: (
        _S,
        "Tenant of an active agent registration; scope of the registered candidate.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/promotion_rollback_monitor.py::ActivationHealthSignal" + _SUFFIX: (
        _S,
        "Tenant of an activation health signal; the rollback monitor is scoped to it.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/search_controller.py::AdasAdmissionContext" + _SUFFIX: (
        _S,
        "Tenant of the admission context of a search run.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/w2_store.py::W2SearchResult" + _SUFFIX: (
        _S,
        "Tenant of a stored search result; the store is scoped to it.",
    ),
    "intergrax/runtime/events/transport_read.py::RuntimeEventView" + _SUFFIX: (
        _S,
        "Optional (None allowed) tenant of a persisted runtime event as the debug API returns it (FRZ-TEN-07).",
    ),
    "intergrax/contracts/delegated_execution_provider.py::DelegatedExecutionContext" + _SUFFIX: (
        _S,
        "Required tenant of the admitted delegated child context; stamped on provider invocation evidence "
        "(FRZ-TEN-10).",
    ),
    "intergrax/contracts/provider_invocation.py::ProviderInvocation" + _SUFFIX: (
        _S,
        "Required tenant of a provider invocation record; store reads are scoped to it (FRZ-TEN-10).",
    ),
    "intergrax/contracts/provider_invocation.py::ProviderInvocationOutcome" + _SUFFIX: (
        _S,
        "Required tenant of a provider outcome; must equal the invocation tenant (FRZ-TEN-10).",
    ),
    "intergrax/runtime/execution/delegated_execution/service.py::DelegatedExecutionWorkUnit" + _SUFFIX: (
        _S,
        "Required tenant of an admitted delegated work unit; projected into the child context.",
    ),
    "intergrax/runtime/governance/orchestration_consequential_effect_reliability_boundary.py::"
    "ProviderInvocationOrchestrationConsequentialEffectReliabilityBoundary" + _SUFFIX: (
        _S,
        "Required tenant of the reliability boundary; stamped on its invocations and outcomes (FRZ-TEN-10).",
    ),
    "intergrax/contracts/delegated_execution_query.py::DelegatedInvocationCorrelationQuery" + _SUFFIX: (
        _S,
        "Required tenant of a delegated correlation query; matches and cursors are scoped to it (FRZ-TEN-10).",
    ),
    "intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py::LabPublicationConsent" + _SUFFIX: (
        _S,
        "Required non-blank tenant of a LAB publication consent (AHS-XP-03, #1837); publication refuses a consent "
        "whose tenant differs from the identity tenant.",
    ),
    "intergrax/memory/contracts/trusted_experience.py::ExperienceScope" + _SUFFIX: (
        _S,
        "Required non-blank owning tenant of a trusted-experience scope (AHS-XP-03, #1793); every store "
        "statement is keyed by tenant and workspace.",
    ),
    "intergrax/runtime/adaptive/promotion_authority.py::PromotionDecision" + _SUFFIX: (
        _S,
        "Tenant of an AHI promotion decision (AHS-XP-04, #1794); verification raises on a tenant mismatch "
        "and the approval lookup is called with the same tenant.",
    ),
    "intergrax/runtime/adaptive/activation_consistency.py::ActivationOperation" + _SUFFIX: (
        _S,
        "Required tenant of a recorded AHI activation operation (AHS-XP-06, #1877); it is part of the operation "
        "fingerprint (an operation id reused for another tenant raises a conflict) and restart reconciliation "
        "reads the active pointer under the same tenant.",
    ),
    "intergrax/runtime/execution/budget/aggregate_accounting.py::AccountingScope" + _SUFFIX: (
        _S,
        "Required non-blank tenant of an aggregate accounting scope (AHS-XP-02, #1789); books are keyed by "
        "the whole scope, so tenants never share a book.",
    ),
    "intergrax/runtime/governance/contracts/stage_approval.py::StageApprovalScope" + _SUFFIX: (
        _S,
        "Required non-empty tenant of a stage approval binding (AHS-XP-07, #1796); verify and revoke refuse "
        "a scope that differs from the stored one (SCOPE_MISMATCH).",
    ),
    "intergrax/runtime/adaptive/agent_design_search/search_evaluator.py::SearchEvaluation" + _SUFFIX: (
        _S,
        "Required owning tenant of an advisory search evaluation (AHS-W3-01, #1967); it is stamped on the eval "
        "runs of both arms, and scoring refuses a run of another tenant. The tenant the arms were executed "
        "under is not compared with it.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/selection_report.py::SelectionReport" + _SUFFIX: (
        _S,
        "Owning tenant of a stored selection report; the stores key it as (tenant_id, search_run_id) and get() "
        "reads only that tenant's row, and the report digest covers it.",
    ),
    "intergrax/runtime/task/root_execution_port.py::RootExecutionRequest" + _SUFFIX: (
        _S,
        "Required tenant of a root execution request (AHS-XP-01, #1792); the default admission refuses a "
        "blank tenant (tenant_missing) and the task is created with it.",
    ),
    "intergrax/queueing/providers/kafka/kafka_delivery.py::KafkaEnvelope" + _SUFFIX: (
        _S,
        "Required non-blank tenant named by a consumed Kafka message (parse_envelope drops a message without "
        "one); the worker keys status, result, task index and authority-record reads by it. It comes from the "
        "broker message, so it names the tenant and is not a trust root.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/consumer_contracts.py::AdasSearchRequest" + _SUFFIX: (
        _S,
        "Required non-empty tenant of an ADAS consumer search question; with workspace_id it names the scope the ADAS "
        "owner admits or refuses.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/consumer_contracts.py::AdasSearchResult" + _SUFFIX: (
        _S,
        "Owning tenant of the recorded result of one consumer search; it authorizes nothing.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/consumer_contracts.py::AdasExperienceRequest" + _SUFFIX: (
        _S,
        "Required non-empty tenant of a scoped experience retrieval request (with workspace_id).",
    ),
    "intergrax/runtime/adaptive/agent_design_search/consumer_contracts.py::AdasExperienceResult" + _SUFFIX: (
        _S,
        "Tenant of an advisory experience retrieval result; it authorizes nothing.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/consumer_contracts.py::AdasPromotionProposal" + _SUFFIX: (
        _S,
        "Required non-empty tenant of a promotion stage proposal; approval stays with its owner.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/evidence_export.py::AdasEvidenceExport" + _SUFFIX: (
        _S,
        "Tenant of one search's evidence export; the export refuses another tenant's identity and every "
        "exported record outside the tenant and workspace.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/experience_effect.py::ExperienceSearchSetting" + _SUFFIX: (
        _S,
        "Tenant of a recorded search setting; reads are keyed by tenant, workspace and search run.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/experience_feedback.py::ExperienceFeedbackReport" + _SUFFIX: (
        _S,
        "Tenant of the feedback applied for one search run (with workspace_id).",
    ),
    "intergrax/runtime/adaptive/agent_design_search/experience_usage.py::ExperienceUsageRecord" + _SUFFIX: (
        _S,
        "Owning tenant of an experience usage record; the journal reads by tenant, workspace and search run.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/pattern_objective_source.py::PatternObjectiveProposal" + _SUFFIX: (
        _S,
        "Required tenant the process patterns were mined for; a blank tenant is refused.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/selection_report.py::SearchRunReport" + _SUFFIX: (
        _S,
        "Owning tenant of a stored search run report; the stores key it by tenant, workspace and search run.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/shared_selection.py::SelectionRunScope" + _SUFFIX: (
        _S,
        "Tenant of a selection run scope; it comes from the admission context, never from a candidate.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/stage_records.py::AdasStageRecord" + _SUFFIX: (
        _S,
        "Required non-blank tenant of a stage record; every read is bound to one tenant and workspace.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/data_lifecycle.py::AdasDataLifecycleEvent" + _SUFFIX: (
        _S,
        "Tenant of the audit record of one data operation; the authorizer refuses a principal of another tenant, "
        "and the event is published under this tenant.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/data_lifecycle.py::AdasDataLifecycleReport" + _SUFFIX: (
        _S,
        "Tenant of one hold, compaction or purge report; the operation is authorized for that tenant and workspace.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/promotion_contracts.py::AdasShadowRunRecord" + _SUFFIX: (
        _S,
        "Required non-empty tenant of one shadow execution record; the journal reads it by tenant and workspace.",
    ),
    "intergrax/runtime/adaptive/agent_design_search/data_authorization.py::AdasDataAuthorization" + _SUFFIX: (
        _S,
        "Tenant of one issued allow decision, set by AdasDataOperationAuthorizer after it checked the principal's "
        "tenant and the control plane permitted; a store refuses the authorization for another tenant or workspace.",
    ),
}

# Surfaces of the 819-pin that no longer exist: B-D8 (92ee26bf3) removed the tenant field from these
# application artifact reference models.
REPLAY_P7_REMOVED_SURFACE_IDS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/applications/contracts/application_artifacts.py::ApplicationArtifactRef" + _SUFFIX,
        "intergrax/applications/contracts/application_artifacts.py::SandboxArtifactRef" + _SUFFIX,
        "intergrax/applications/contracts/application_artifacts.py::WorkspaceArtifactRef" + _SUFFIX,
    }
)

# SHA-256 (replay_class_field_ids_sha256) of all 908 class-field surface ids at the AHS-W8-05 re-pin.
# A swap that keeps the count (one carrier removed, another added) changes it.
TENANT_X_REPLAY_CLASS_FIELD_IDS_SHA256: Final[str] = "55bcd68ca096afe7085145e08c59089e32da3af64e46a5463d630edcd204bb6f"


def replay_class_field_ids_sha256(ids: Iterable[str]) -> str:
    """SHA-256 of the sorted class-field surface ids joined by newlines (no trailing newline)."""
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def replay_carrier_delta_violations(
    *,
    discovered: frozenset[str],
    pin_total: int,
    final_total: int = TENANT_X_FINAL_IMMUTABLE_CARRIER_TOTAL,
    base_ids: frozenset[str] = REPLAY_DELTA_CLASS_FIELD_SURFACE_IDS,
    added: Mapping[str, tuple[str, str]] | None = None,
    removed: frozenset[str] | None = None,
    ids_sha256: str | None = None,
) -> list[str]:
    """Return every way the discovered class-field carriers disagree with the classification.

    Pure: the arguments default to the module data, so tests can pass mutated copies.
    ``discovered`` is the set of class-field ``surface_id`` values found by the scan.
    """
    added_map = REPLAY_P7_ADDED_CLASSIFICATION if added is None else added
    removed_ids = REPLAY_P7_REMOVED_SURFACE_IDS if removed is None else removed
    expected_digest = TENANT_X_REPLAY_CLASS_FIELD_IDS_SHA256 if ids_sha256 is None else ids_sha256
    added_ids = frozenset(added_map)
    found: list[str] = []

    expected_delta = len(base_ids) + len(added_ids) - len(removed_ids)
    if pin_total != final_total + expected_delta:
        found.append(
            f"pin {pin_total} != final {final_total} + base {len(base_ids)} + added {len(added_ids)}"
            f" - removed {len(removed_ids)}"
        )
    if len(discovered) - final_total != expected_delta:
        found.append(
            f"delta {len(discovered) - final_total} (discovered {len(discovered)}) != classified delta {expected_delta}"
        )
    if len(discovered) != pin_total:
        found.append(f"discovered total {len(discovered)} != pin {pin_total}")

    for name, left, right in (
        ("base/added", base_ids, added_ids),
        ("base/removed", base_ids, removed_ids),
        ("added/removed", added_ids, removed_ids),
    ):
        both = left & right
        if both:
            found.append(f"classification overlap {name}: {sorted(both)[:3]}")

    gone = (base_ids | added_ids) - discovered
    if gone:
        found.append(f"classified carriers not discovered: {sorted(gone)[:5]}")
    present = removed_ids & discovered
    if present:
        found.append(f"removed carriers still discovered: {sorted(present)[:5]}")

    for sid in sorted(added_ids):
        entry = added_map[sid]
        role, reason = entry if isinstance(entry, tuple) and len(entry) == 2 else (None, None)
        if role not in REPLAY_P7_ROLES:
            found.append(f"role {role!r} of {sid} is outside {sorted(REPLAY_P7_ROLES)}")
        if not isinstance(reason, str) or not reason.strip():
            found.append(f"reason of {sid} is missing")

    actual_digest = replay_class_field_ids_sha256(discovered)
    if actual_digest != expected_digest:
        found.append(f"class-field ids digest {actual_digest} != pinned {expected_digest}")
    return found


def assert_replay_carrier_delta_classified() -> None:
    discovered = frozenset(c.surface_id for c in raw_discovery_candidates() if c.discovery_kind == "class.field.tenant")
    violations = replay_carrier_delta_violations(
        discovered=discovered,
        pin_total=TENANT_X_REPLAY_HEAD_CARRIER_TOTAL,
        ids_sha256=TENANT_X_REPLAY_CLASS_FIELD_IDS_SHA256,
    )
    assert not violations, f"replay carrier delta violations: {violations}"
