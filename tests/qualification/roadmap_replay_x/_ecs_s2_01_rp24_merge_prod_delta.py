# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP24 production delta dispositions: development f530dfec71 (PR 2461) merged into the campaign branch.

Development recorded no ledger row for these files. One path-exact row per product file of that pull request, head =
the merge. The descriptions are derived mechanically from the diff (module docstring and changed definitions); they
were not written by reading each change. The witness is an existing test file that imports the module or names a
symbol of it; where no test does, the row
says through which caller it is covered. A row is not a ``witness=PASS`` claim. Produced by the implementer; not
an independent verification.
"""

from __future__ import annotations

from typing import Final

# Merge of development f530dfec71 into ecs-s2-01-rp24.
ECS_S2_01_RP24_MERGE_QUALIFICATION_HEAD: Final[str] = "2d5d84ef2d8e356174e95dc6da38c230b0ad5172"

ECS_S2_01_RP24_MERGE_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "agents/lab/plan_agents.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (127 lines): Generic model-backed Reflex agents of "
            "a plan: working nodes and a node that combines them; defines LabPlanAgent, PlanRole."
        ),
        "tests/integration/runtime/adaptive/agent_design_search/test_ahs_w2_06_full_lifecycle.py",
    ),
    (
        "intergrax/applications/_shared/adaptive_runtime_bridge.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+5 -0); changes "
            "apply_adaptive_profile_to_runtime_config, apply_adaptive_profiles_from_environment."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_06_host_wiring.py",
    ),
    (
        "intergrax/applications/_shared/adaptive_wiring.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+24 -2); changes ApplicationAdaptiveWiring, "
            "wire_adaptive_profile."
        ),
        "tests/unit/runtime/adaptive/test_adaptive_apply_wave4.py",
    ),
    (
        "intergrax/applications/_shared/application_composition_context.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+5 -0); changes ApplicationCompositionContext, "
            "composition_for_factory_context."
        ),
        "tests/unit/architecture/test_ebh_2d_a_application_build_context_boundary.py",
    ),
    (
        "intergrax/applications/_shared/environment_wiring.py",
        ("f530dfec71 (PR 2461, Adaptive Harness): changed (+3 -0); changes wire_application_environment."),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_05_promotion_composition.py",
    ),
    (
        "intergrax/applications/_shared/runtime_config_bridge.py",
        ("f530dfec71 (PR 2461, Adaptive Harness): changed (+2 -0); changes materialize_runtime_config."),
        "tests/unit/applications/test_runtime_config_bridge.py",
    ),
    (
        "intergrax/memory/contracts/experience_quality.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (198 lines): Memory-owned knowledge quality "
            "controls of trusted experience (AHS-W4-05); defines AuthorizedExperienceQualityPort, "
            "ExperienceCompactionReport, ExperienceContradiction, ExperienceDemotion, ExperienceEvaluation and 10 "
            "more."
        ),
        "tests/unit/memory/test_ahs_w4_05_quality.py",
    ),
    (
        "intergrax/memory/contracts/trusted_experience.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+42 -6); adds ExperiencePermission, require_caller; "
            "changes ExperienceAuthorizationDenied, PublicationAuthorization, TrustedExperiencePort, "
            "TrustedExperiencePort.delete, TrustedExperiencePort.place_legal_hold and 2 more."
        ),
        "tests/unit/memory/test_trusted_experience_port.py",
    ),
    (
        "intergrax/memory/experience_quality.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (228 lines): Screening, redaction, contradiction "
            "and ranking rules shared by every Memory experience backing (AHS-W4-05); defines "
            "CallerBoundExperienceQuality, StructuralProvenanceVerifier, find_contradictions, looks_poisoned, "
            "quality_state and 3 more."
        ),
        "tests/unit/memory/test_ahs_w6_05_experience_grants.py",
    ),
    (
        "intergrax/memory/stores/sqlite_trusted_experience_store.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+346 -42); adds "
            "SQLiteTrustedExperienceService._append_event, "
            "SQLiteTrustedExperienceService._carry_over_legacy_rows, "
            "SQLiteTrustedExperienceService._delete_locked, SQLiteTrustedExperienceService._insert_event, "
            "SQLiteTrustedExperienceService._remove and 13 more; changes SQLiteTrustedExperienceService.__init__, "
            "SQLiteTrustedExperienceService._publish_locked, SQLiteTrustedExperienceService._set_status, "
            "SQLiteTrustedExperienceService.delete, SQLiteTrustedExperienceService.grant_publisher and 4 more."
        ),
        "tests/unit/memory/test_sqlite_trusted_experience_store.py",
    ),
    (
        "intergrax/memory/trusted_experience_service.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+216 -22); adds "
            "InMemoryTrustedExperienceService._append_event, InMemoryTrustedExperienceService._remove, "
            "InMemoryTrustedExperienceService._require, InMemoryTrustedExperienceService._require_locked, "
            "InMemoryTrustedExperienceService._snapshot and 10 more; changes "
            "InMemoryTrustedExperienceService.__init__, InMemoryTrustedExperienceService.delete, "
            "InMemoryTrustedExperienceService.place_legal_hold, InMemoryTrustedExperienceService.publish, "
            "InMemoryTrustedExperienceService.release_legal_hold and 3 more."
        ),
        "tests/unit/memory/test_trusted_experience_port.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/adaptive_stopping.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+66 -13); adds _objective_reached, "
            "_too_many_invalid, _unsafe, arm_stop_reason, improvement_estimate; changes AdasStopReason, "
            "decide_continuation, expected_improvement."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w5_stopping_and_economics.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/archive.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+427 -2); adds AdasArchiveRemovalReport, "
            "AdasRetentionPolicy, AdasRetentionPolicy.__post_init__, AgentDesignArchiveRetention, "
            "AgentDesignArchiveRetention.compact and 18 more; changes InMemoryAgentDesignArchive, "
            "InMemoryAgentDesignArchive.__init__, InMemoryAgentDesignArchive.append_candidate_snapshot, "
            "InMemoryAgentDesignArchive.append_deployment_state, "
            "InMemoryAgentDesignArchive.append_sealed_evidence_bundle."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_06_archive_retention.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/candidate_evaluator.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+22 -2); adds AgentCandidateEvaluator.dataset, "
            "AgentCandidateEvaluator.thresholds, ComparativeEvaluation.sealed_thresholds; changes "
            "AgentCandidateEvaluator.__init__, AgentCandidateEvaluator._result, AgentCandidateEvaluator.evaluate."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_contracts.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/candidate_selection.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+37 -17); changes SelectionDecision, "
            "SelectionDecision.decision_digest, select_among_candidates."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_04_selection_robustness.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/canonical_execution_adapter.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+117 -2); adds "
            "CanonicalAdasRootExecutionAdapter._execute_one, "
            "CanonicalAdasRootExecutionAdapter._execute_scenarios, _arm_execution_id, _split_budget, _total; "
            "changes CanonicalAdasRootExecutionAdapter, CanonicalAdasRootExecutionAdapter.execute_root."
        ),
        "tests/unit/runtime/task/test_root_execution_port.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/composition.py",
        ("f530dfec71 (PR 2461, Adaptive Harness): changed (+2 -0); changes compose_candidates."),
        "tests/unit/runtime/adaptive/agent_design_search/test_w2_search.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/consumer_contracts.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+164 -1); adds AdasCandidateOutcome, "
            "AdasExperienceItem, AdasExperienceRequest, AdasExperienceResult, AdasPromotionProposal and 5 more; "
            "changes IntelligencePackageEvidence."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_w8_consumers.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/contract_mapping.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (195 lines): Mapping between the public consumer "
            "contracts and the ADAS owner types (AHS-W8-01); defines from_promotion_request, from_recall, "
            "from_search_run, from_w2_result, retrieve_experience and 3 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w8_01_public_contracts.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/contracts.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+139 -18); adds "
            "AgentCandidateEvidenceBundle._omit_default_thresholds, W2AgentCandidateDraft._distinct_surfaces, "
            "W2BlindDrawTrace, W2CompositeConfigurationDelta, W2CompositeConfigurationDelta._distinct and 4 more; "
            "changes AdasW1SelectionAccountingEvidence, AdasW1SelectionAccountingEvidence._accounting_roots, "
            "AdasW1SelectionAccountingEvidence._w1_accounting_shape, AgentCandidateEvidenceBundle, "
            "AgentCandidateEvidenceBundle._evaluation_refs_resolve_to_embedded_runs and 5 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_contracts.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/data_authorization.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (114 lines): AHS-W6-06 (M-5): the proof of an allow "
            "decision that every destructive ADAS store operation requires; defines AdasDataAction, "
            "AdasDataAuthorization, AdasDataLifecycleRefused, require_data_authorization, "
            "require_run_purge_authorization."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_06_data_lifecycle.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/data_lifecycle.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (605 lines): AHS-W6-06: retention, legal hold and "
            "purge over the ADAS stores, authorized and audited; defines AdasDataLifecycleEvent, "
            "AdasDataLifecycleEventSink, AdasDataLifecycleReport, AdasDataLifecycleService, "
            "AdasDataOperationAuthorizer and 6 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_06_data_lifecycle.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/data_lifecycle_composition.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (92 lines): LAB composition of the ADAS data "
            "lifecycle: retention, legal hold and purge (AHS-W6-06); defines AdasDataLifecycleCompositionError, "
            "compose_lab_adas_data_lifecycle."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_06_data_lifecycle.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/economic_evaluation.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (157 lines): AHS-W5-05: cost per verified success "
            "of baseline and selection, search cost and benefit interval; defines AdasBenefitInterval, "
            "AdasEconomicEvaluation, evaluate_search_economics."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_04_05_economics.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/evidence_export.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (251 lines): Tenant-scoped, digest-bound, redacted "
            "export of one search's evidence (AHI-ADAS-90.8); defines AdasEvidenceExport, "
            "AdasEvidenceExportError, export_search_evidence, redact_for_export."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_06_composed_export.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experience_completion.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (134 lines): What happens to experience after a "
            "search (AHS-W4-02, AHS-W4-04); defines AdasExperienceFollowUp, AdasSearchExperienceResult, "
            "ExperienceFollowUpResult, ExperiencePublicationResult, ExperiencePublicationStatus and 1 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w4_04_composed_wiring.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experience_contracts.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+41 -0); adds ExperiencePublicationFailed, "
            "_verdicts, shows_no_regression; changes AdasExperienceReference, derive_experience_reference."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_experience.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experience_effect.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (253 lines): Measured effect of experience "
            "retrieval over distinct tasks of one task class (AHS-W4-04); defines CriterionRegression, "
            "EffectStatus, ExperienceEffectJournal, ExperienceEffectMeter, ExperienceEffectResult and 2 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w4_04_effect.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experience_feedback.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (246 lines): Feedback of evaluated search outcomes "
            "onto the experience a search used (AHS-W4-04); defines ArchiveSearchOutcomeReader, ArmRates, "
            "EvaluatedCandidate, ExperienceFeedback, ExperienceFeedbackEntry and 3 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w4_04_feedback.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experience_memory.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+19 -2); adds "
            "ExperienceRecall.deprioritized_deltas, ExperienceRecall.preferred_deltas; changes ExperienceRecall, "
            "ExperienceRecall.blocked_deltas, ExperienceRecall.supporting."
        ),
        "tests/unit/memory/test_trusted_experience_port.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experience_port_adapter.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+72 -6); adds ArchiveExperienceProvenanceVerifier, "
            "ArchiveExperienceProvenanceVerifier.__init__, ArchiveExperienceProvenanceVerifier.checks_against, "
            "ArchiveExperienceProvenanceVerifier.verify, RefusedExperienceRecall and 1 more; changes "
            "PortExperienceMemory.publish, PortExperienceMemory.recall."
        ),
        "tests/unit/memory/test_trusted_experience_port.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experience_strategy.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+120 -28); adds _record_usage, _supporting_ids; "
            "removes _annotated; changes ExperienceGuidedVariantStrategy, "
            "ExperienceGuidedVariantStrategy.__init__, ExperienceGuidedVariantStrategy.propose_explained, "
            "propose_w2_with_experience."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_experience.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experience_usage.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (118 lines): Trace from a proposal to the "
            "experience it used (AHS-W4-03), read later by feedback (AHS-W4-04); defines ExperienceUsageJournal, "
            "ExperienceUsageRecord, InMemoryExperienceUsageJournal."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w4_04_effect.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experiment_allocation.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (197 lines): AHS-W5-02/03: expected-value "
            "allocation of the remaining budget and dominated-candidate pruning; defines AdasAllocation, "
            "AdasExperimentProposal, AdasValueJustification, allocate_experiments, dominated_candidates."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_02_03_allocation.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experiment_bridge.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+44 -2); adds "
            "AdasExperimentBridge.one_root_per_scenario, AdasPerScenarioRootPort, "
            "AdasRootExecutionOutcome.root_execution_ids; changes AdasExperimentBridge.run_configuration_arm, "
            "AdasRootExecutionPort, AdasRootExecutionRequest, AdasScenarioDispatch, AdasScenarioResult."
        ),
        "tests/unit/runtime/task/test_root_execution_port.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experiment_budget.py",
        ("f530dfec71 (PR 2461, Adaptive Harness): changed (+2 -0); changes AdasReservationRecord."),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_clause_gaps_budget.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/hooks.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+3 -2); changes "
            "AgentDesignHookDispatcher._bounded_by_gate, AgentDesignHookDispatcher.review_stage."
        ),
        "tests/unit/runtime/adaptive/test_ahs_w4_01_events_hooks.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/intelligence_evidence.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+62 -24); adds _experience_claims; changes _entry, "
            "_pattern_references, map_intelligence_evidence."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_w8_consumers.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+176 -6); adds LabExperienceFollowUp, "
            "LabExperienceFollowUp.__init__, LabExperienceFollowUp.after_search, LabExperienceProvenanceRequired, "
            "LabExperienceService and 5 more; changes LabExperienceComposition, LabW2ExperienceStrategy.__init__, "
            "LabW2ExperienceStrategy.propose, compose_lab_experience, compose_lab_search_controller and 1 more."
        ),
        "tests/unit/memory/test_trusted_experience_port.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/model_call_accounting.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (309 lines): Accounting of assessor, comparator and "
            "strategy model calls, shared by the W1 and W2 searches; defines ModelCallBound, ModelCallGate, "
            "ModelCallRecorder, ModelCallRefused, ModelCallReserver and 7 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_model_call_reservation.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/multi_criteria.py",
        ("f530dfec71 (PR 2461, Adaptive Harness): changed (+5 -0); adds require_bound_evidence."),
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_w8_consumers.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/owner_accounting_adapter.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+68 -10); adds "
            "OwnerAggregateAccountingAdapter.is_durable, OwnerAggregateAccountingAdapter.reserve_model_call; "
            "changes OwnerAggregateAccountingAdapter.read_limits, OwnerAggregateAccountingAdapter.read_records."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w2_model_call_accounting.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/paired_statistics.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (27 lines): The one 95 percent Student t interval "
            "of a mean paired difference (AHS-W4-04, AHS-W5-05); defines paired_t_interval."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_06_host_wiring.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/pattern_objective_source.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (56 lines): ``ProcessPatternMiner`` results as "
            "typed search objective proposals (AHS-W4-04); defines PatternObjectiveProposal, "
            "objective_proposals_from_patterns."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w4_04_pattern_objectives.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/promotion_bridge.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+427 -123); adds "
            "AgentCandidatePromotionBridge._approval_is_live, AgentCandidatePromotionBridge._candidate_payload, "
            "AgentCandidatePromotionBridge._emit, AgentCandidatePromotionBridge._emit_event, "
            "AgentCandidatePromotionBridge._submission and 11 more; removes "
            "AgentCandidatePromotionBridge._apply_effect, AgentCandidatePromotionBridge._require_approval, "
            "AgentCandidatePromotionBridge._rollback_effect, AgentCandidatePromotionBridge._transition, "
            "_fold_person and 1 more; changes AgentCandidatePromotionBridge, "
            "AgentCandidatePromotionBridge._complete, AgentCandidatePromotionBridge._register, "
            "AgentCandidatePromotionBridge.prepare, AgentCandidatePromotionBridge.promote and 3 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w6_promotion.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/promotion_composition.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (206 lines): LAB composition of ADAS promotion, "
            "activation, verification and rollback (AHS-W6-01 to W6-05); defines AdasPromotionComposition, "
            "AdasPromotionCompositionError, AdasPromotionStores, ResumedVerification, compose_lab_adas_promotion."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_05_promotion_composition.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/promotion_contracts.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+28 -23); adds AdasShadowRunRecord; removes "
            "DenyingPromotionAuthority, DenyingPromotionAuthority.approval_for, PromotionApproval, "
            "PromotionAuthorityPort, PromotionAuthorityPort.approval_for; changes AgentCandidatePromotionRequest, "
            "AgentCandidatePromotionRequest.operation_id, PromotionOperation."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w6_promotion.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/promotion_evidence.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+47 -3); adds stage_evidence_bundle; changes "
            "_bundle_gaps, require_complete_attestations."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w6_promotion.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/promotion_journal.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+198 -0); adds "
            "InMemoryPromotionOperationJournal.pending_operations, "
            "InMemoryPromotionOperationJournal.record_shadow_run, "
            "InMemoryPromotionOperationJournal.record_verification, InMemoryPromotionOperationJournal.shadow_run, "
            "InMemoryPromotionOperationJournal.shadow_runs and 19 more; changes "
            "InMemoryPromotionOperationJournal.__init__, SQLitePromotionOperationJournal.__init__."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w6_promotion.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/promotion_owner_adapters.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+3 -0); changes ExecutionEffectObservation, "
            "OwnerPromotionEvidence._effects."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w6_gap_closure.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/promotion_rollback_monitor.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+142 -1); adds AdasActivationVerifier, "
            "AdasActivationVerifier.activate_and_verify, AdasActivationVerifier.verify, _trigger_of; changes "
            "AdasRollbackMonitor.check."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w6_gap_closure.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/promotion_shadow.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (324 lines): LAB shadow execution: run an approved "
            "candidate and observe it (AHS-W6-03); defines AdasShadowEvidence, AdasShadowExecution, "
            "AdasShadowRefused, AdasShadowSettings."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_03_shadow_execution.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/public_contract.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (118 lines): The only ADAS module a consumer "
            "outside the package may import (AHS-W8-01)."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w8_01_public_contracts.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/resource_economics.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+70 -3); adds AdasConfigurationOption, "
            "AdasConfigurationRanking, AdasRejectedConfiguration, rank_configurations; changes "
            "AdasResourceRecommendation, recommend_model_and_tools."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_04_05_economics.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/scenario_design.py",
        ("f530dfec71 (PR 2461, Adaptive Harness): changed (+42 -0); adds scenario_search_request."),
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_w8_consumers.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/search_budget_store.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (268 lines): AHS-W5-01: durable per-search envelope "
            "declaration and consumption report; defines AdasDurableBudgetReport, AdasSearchBudgetStoreError, "
            "SQLiteAdasSearchBudgetStore."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_06_isolation.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+137 -112); adds AdasPairwiseSettings, "
            "AgentDesignSearchController._complete_experience, AgentDesignSearchController._settle_priced, "
            "AgentDesignSearchController.experience_result; removes _ModelCallRecorder, "
            "_ModelCallRecorder.record_model_call, _ModelCallTiming, _ModelCallTiming.drain_model_wall_seconds, "
            "_ModelUsageDrain and 3 more; changes AdasSelectionSettings, AgentDesignSearchController.__init__, "
            "AgentDesignSearchController._account_model_calls, AgentDesignSearchController._decide_robustly, "
            "AgentDesignSearchController._publish_experience and 3 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/search_envelope.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+10 -7); changes AdasSearchBudgetReport, "
            "build_search_budget_report, rederive_totals."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_06_isolation.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/search_policy.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+10 -3); adds AgentDesignSearchPolicy._add_money; "
            "changes AgentDesignSearchPolicy, AgentDesignSearchPolicy.charge_model_call, "
            "AgentDesignSearchPolicy.reconcile_execution."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/secret_rule.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (43 lines): Static-gate rule: no candidate carries "
            "a secret-like value (AHS-W6-06); defines find_secret_locations, is_secret."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_06_controller_wiring.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/selection_report.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+367 -23); adds "
            "InMemorySelectionReportStore.get_run, InMemorySelectionReportStore.purge_scope, "
            "InMemorySelectionReportStore.put_run, PairwiseReportEntry, RunEconomicsSummary and 19 more; removes "
            "_failures; changes InMemorySelectionReportStore.__init__, InMemorySelectionReportStore.get, "
            "InMemorySelectionReportStore.put, ReportOutcome, SQLiteSelectionReportStore and 8 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_04_shared_selection.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/selection_robustness.py",
        ("f530dfec71 (PR 2461, Adaptive Harness): changed (+4 -0); adds RobustnessPolicy.covers_held_out_text."),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_04_selection_robustness.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/shared_selection.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (383 lines): Shared selection over a baseline and N "
            "evaluated candidates, single changes and composites (AHS-W3-04); defines SelectionCandidate, "
            "SelectionRunScope, SharedSelection, SharedSelectionSettings, UnevaluatedCandidate and 2 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_04_shared_selection.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/sqlite_archive.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+227 -1); adds SQLiteAgentDesignArchive._remove, "
            "SQLiteAgentDesignArchive.compact, SQLiteAgentDesignArchive.is_durable, "
            "SQLiteAgentDesignArchive.place_legal_hold, SQLiteAgentDesignArchive.purge_scope and 2 more; changes "
            "SQLiteAgentDesignArchive.append_candidate_snapshot, "
            "SQLiteAgentDesignArchive.append_deployment_state, "
            "SQLiteAgentDesignArchive.append_sealed_evidence_bundle."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_sqlite_experience_store.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py",
        ("f530dfec71 (PR 2461, Adaptive Harness): changed (+11 -2); changes SQLiteAdasExperienceStore.__init__."),
        "tests/unit/runtime/adaptive/agent_design_search/test_sqlite_experience_store.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/sqlite_experience_usage_journal.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (145 lines): Durable, tenant- and workspace-scoped "
            "journal of experience usage and search settings (AHS-W4-04); defines SQLiteExperienceUsageJournal."
        ),
        "tests/unit/memory/test_trusted_experience_port.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/sqlite_trial_journal.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+157 -1); adds SQLiteAdasTrialJournal.allocations, "
            "SQLiteAdasTrialJournal.economic_evaluation, SQLiteAdasTrialJournal.is_durable, "
            "SQLiteAdasTrialJournal.purge_scope, SQLiteAdasTrialJournal.record_allocation and 3 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w2_stops.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/stage_completeness.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (109 lines): Completeness of the stage records of "
            "one search: a skipped mandatory stage is named (AHS-W2-06); defines AdasStageCompleteness, "
            "AdasStageIncompleteError, check_stage_completeness, require_stage_completeness."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_06_lifecycle.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/stage_lifecycle.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+218 -41); adds AdasStageRunner._cancelled, "
            "AdasStageRunner._close, AdasStageRunner._gate_start, AdasStageRunner._open, "
            "AdasStageRunner._record_end and 2 more; removes AdasStageRunner._begin; changes AdasStageRunner, "
            "AdasStageRunner.__init__, AdasStageRunner._emit, AdasStageRunner._finish, AdasStageRunner._stop and "
            "4 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_06_lifecycle.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/stage_records.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (302 lines): Durable, versioned, append-only "
            "records of ADAS stages (AHS-W2-06); defines AdasStageProtocol, AdasStageRecord, "
            "AdasStageRecordError, AdasStageRecordStore, AdasStageStatus and 3 more."
        ),
        "tests/unit/runtime/adaptive/test_ahs_w4_01_events_hooks.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/static_gate.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+68 -39); adds _secret_rejection; changes "
            "AgentStaticGate.validate_candidate, AgentStaticGate.validate_w2_candidate."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_01_static_gate.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/strategies.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+189 -29); adds BlindControlRefused, "
            "BlindUniformW2Strategy, BlindUniformW2Strategy.__init__, BlindUniformW2Strategy._require_lab, "
            "BlindUniformW2Strategy.propose and 6 more; changes RuleBasedW2VariantStrategy._draft, "
            "RuleBasedW2VariantStrategy.propose."
        ),
        "tests/unit/runtime/adaptive/test_ahs_w4_01_events_hooks.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/trials.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+333 -70); adds AdasArmMeasurementResult, "
            "AdasArmMeasurementResult.parallel_work, AdasArmMeasurementResult.wall_seconds, AdasArmMeterPort, "
            "AdasArmMeterPort.finish and 13 more; changes W2TrialRunner, W2TrialRunner._admit, "
            "W2TrialRunner._arm, W2TrialRunner._batch, W2TrialRunner._check_batch_fits and 3 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_03_probing.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+1454 -247); adds "
            "W2DesignSearchController._allocate, W2DesignSearchController._append, "
            "W2DesignSearchController._arm_delta, W2DesignSearchController._arm_requests, "
            "W2DesignSearchController._arm_runs and 47 more; changes W2DesignSearchController.__init__, "
            "W2DesignSearchController._compose_and_verify, W2DesignSearchController._evaluate, "
            "W2DesignSearchController._gate_drafts, W2DesignSearchController._request and 7 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w2_search.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/w2_settings.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (163 lines): Mandatory parts of one W2 search "
            "(AHS-W2-06); defines W2SearchCompositionError, W2SearchIdentity, W2SearchSettings."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_06_controller_wiring.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/w2_store.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+76 -1); adds InMemoryW2Store._delete, "
            "InMemoryW2Store._scoped_rows, InMemoryW2Store.purge_scope, SQLiteW2Store._delete, "
            "SQLiteW2Store._scoped_rows and 1 more; changes InMemoryW2Store, SQLiteW2Store.__init__, "
            "W2ResourceAccounting, W2SearchResult."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w2_search.py",
    ),
    (
        "intergrax/runtime/adaptive/canary_traffic.py",
        ("f530dfec71 (PR 2461, Adaptive Harness): changed (+6 -5); changes should_route_canary_traffic."),
        "tests/unit/runtime/adaptive/test_adaptive_apply_wave4.py",
    ),
    (
        "intergrax/runtime/adaptive/contracts.py",
        ("f530dfec71 (PR 2461, Adaptive Harness): changed (+9 -8); changes HarnessOutcomeSignal."),
        "tests/unit/runtime/adaptive/agent_design_search/test_contracts.py",
    ),
    (
        "intergrax/runtime/adaptive/profile_mutation_store.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+162 -2); adds _refuse_workspace_identity, "
            "_workspace_record, _workspace_replay; changes AdaptiveProfileMutationStore.commit_workspace_apply, "
            "AdaptiveProfileMutationStore.commit_workspace_rollback, "
            "InMemoryAdaptiveProfileMutationStore._claim_operation, "
            "InMemoryAdaptiveProfileMutationStore.commit_workspace_apply, "
            "InMemoryAdaptiveProfileMutationStore.commit_workspace_rollback and 3 more."
        ),
        "tests/unit/runtime/adaptive/test_adaptive_apply_wave4.py",
    ),
    (
        "intergrax/runtime/adaptive/profile_resolution.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+68 -17); adds CanaryAuthorizationPort, "
            "CanaryAuthorizationPort.authorizes_canary; changes resolve_profile_versions_for_request."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_03_host_canary.py",
    ),
    (
        "intergrax/runtime/adaptive/profile_version_store.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+45 -0); adds "
            "InMemoryProfileVersionStore.canary_allocations, InMemoryProfileVersionStore.save_canary_allocation, "
            "ProfileVersionStore.canary_allocations, ProfileVersionStore.save_canary_allocation, "
            "SQLiteProfileVersionStore.canary_allocations and 1 more; changes "
            "InMemoryProfileVersionStore.__init__, InMemoryProfileVersionStore.clear, "
            "SQLiteProfileVersionStore._ensure_schema, SQLiteProfileVersionStore.clear."
        ),
        "tests/unit/runtime/adaptive/test_adaptive_apply_wave4.py",
    ),
    (
        "intergrax/runtime/adaptive/promotion_authority.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+319 -3); adds AhiCandidatePromotionAuthority, "
            "AhiCandidatePromotionAuthority._require_approved_version, AhiCandidatePromotionAuthority.apply, "
            "AhiCandidatePromotionAuthority.authorizes_canary, AhiCandidatePromotionAuthority.restore and 10 "
            "more."
        ),
        "tests/unit/runtime/adaptive/test_ahs_w6_candidate_authority.py",
    ),
    (
        "intergrax/runtime/adaptive/signal_collector.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+4 -4); changes SignalAssemblyInput, "
            "SignalCollector.assemble_signal."
        ),
        "tests/unit/runtime/adaptive/test_signal_collector.py",
    ),
    (
        "intergrax/runtime/adaptive/verification_loop.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+98 -16); adds VerificationLoop._run_checks, "
            "VerificationLoop.verify_activation; changes VerificationLoop.verify_target."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_05_verification.py",
    ),
    (
        "intergrax/runtime/adaptive/verification_models.py",
        ("f530dfec71 (PR 2461, Adaptive Harness): changed (+8 -2); changes VerificationCheckId, VerificationResult."),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_05_verification.py",
    ),
    (
        "intergrax/runtime/execution/budget/aggregate_accounting.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+168 -14); adds "
            "AggregateAccountingPort.reserve_model_call, ExecutionAggregateAccounting._accounted, "
            "ExecutionAggregateAccounting._check_fits, ExecutionAggregateAccounting._known_usage, "
            "ExecutionAggregateAccounting.limits and 6 more; changes ExecutionAggregateAccounting.__init__, "
            "ExecutionAggregateAccounting._apply, ExecutionAggregateAccounting._reserve, "
            "ExecutionAggregateAccounting._usage, ExecutionAggregateAccounting.aggregate and 2 more."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w2_model_call_accounting.py",
    ),
    (
        "intergrax/runtime/execution/budget/owner_accounting_factory.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+1 -1); no function or class body changed (imports, "
            "constants, comments)."
        ),
        "tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py",
    ),
    (
        "intergrax/runtime/execution/root_execution_production_composition.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+22 -3); adds "
            "NexusRootRunnerFactory.production_mode; changes NexusRootRunnerFactory, "
            "NexusRootRunnerFactory.__call__, NexusRootRunnerFactory.__init__, "
            "build_production_root_execution_port."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_03_shadow_execution.py",
    ),
    (
        "intergrax/runtime/nexus/tools/invoker.py",
        ("f530dfec71 (PR 2461, Adaptive Harness): changed (+11 -0); changes RuntimeToolInvoker._prepare_invocation."),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_03_shadow_execution.py",
    ),
    (
        "intergrax/runtime/task/root_execution_port.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+30 -8); adds "
            "CanonicalRootExecutionPort.observes_external_effects, "
            "CanonicalRootExecutionPort.runs_production_mode; changes CanonicalRootExecutionPort.execute, "
            "_from_result, _outcome."
        ),
        "tests/unit/runtime/task/test_root_execution_port.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/promotion_approvals.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+23 -103): ADAS stores no approval any more; the SQLite "
            "approval store is removed and the module defines approval_reference_id and recorded_approval_scope."
            " No test imports or names it; the witness covers it through promotion_bridge."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w6_promotion.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/w2_evidence.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (151 lines): Sealed candidate evidence of one "
            "W2 search (AHS-W2-06);"
            " defines W2EvaluatedCandidate, bundle_outcome, seal_w2_bundle."
            " No test imports or names it; the witness covers it through w2_search."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_04_composition.py",
    ),
    (
        "intergrax/runtime/adaptive/signal_emission.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): changed (+13 -4): the task outcome signal records the "
            "run's workspace or none;"
            " adds _workspace_of, import order otherwise."
            " No test imports or names it; the witness covers it through the signal collector it calls."
        ),
        "tests/unit/runtime/adaptive/test_signal_collector.py",
    ),
    (
        "intergrax/runtime/execution/external_effect_scope.py",
        (
            "f530dfec71 (PR 2461, Adaptive Harness): new file (54 lines): Execution-owned record of the "
            "external effects"
            " a shadow execution attempted (AHS-W6-03); defines ExternalEffectRecorder and refuse_external_effects."
            " No test imports or names it; the witness covers it through promotion_shadow and the invoker."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_03_shadow_execution.py",
    ),
)
