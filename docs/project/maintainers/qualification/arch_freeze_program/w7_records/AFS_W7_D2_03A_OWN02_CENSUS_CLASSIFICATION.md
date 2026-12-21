# AFS-W7-17 D2-03A - OWN-02 contract census: group inventory with structural pattern

Item: AFS-W7-17 (package D2). Parent record: `AFS_W7_D2_03_OWN_TRC_BND_LIMITATIONS_RECORD.md` section 4 (ruling 4 of `OD-AF-38-W7-ROW-AUDIT-RULINGS-M3P5-2026-12-20.md`).
Source: `tests/unit/architecture/rw_gates_contract_census_unratified.txt` (111 groups, one per line, in file order), read at `2f641205cc`; the file is unchanged by this package.
Pattern codes (mechanical rules): S1 = same class name in different modules; S2 = a member sits under a `/contracts/` path or is named `*Port` / `*Protocol`; S3 = members in different top-level packages under `intergrax/`; S4 = none of S1-S3 (one package, different class names).
CORRECTION (OD-AF-41 ruling 8, 2026-12-21): the 11 groups with pattern S1 (rows 6, 7, 11, 13, 14, 15, 16, 17, 18, 19, 35) are not distinct responsibilities; they are accepted duplicates, a named bounded exception (ten have identical fields and bodies; row 15 `ExecutionBoundaryExportProfile` differs only in docstring and field descriptions); the baseline may only shrink. The next sentence applies to the other 100 groups only. Each group is classified as distinct responsibilities per the ruling; the module path of each member names its owning package. No `_RATIFIED` entry is added.

| # | members | pattern | classes (module::class) |
| --- | --- | --- | --- |
| 1 | 3 | S3 | `agent_distribution/admin_models.py`::`ControlPlaneTenantScopeDenial`<br>`applications/_shared/task_control_governance.py`::`TaskControlTenantScopeDenial`<br>`runtime/capacity/control_plane_governance.py`::`EcpTenantScopeDenial` |
| 2 | 2 | S4 | `agent_distribution/admin_models.py`::`UpgradeViolationView`<br>`agent_distribution/upgrade_admission.py`::`UpgradeAdmissionViolation` |
| 3 | 2 | S4 | `agent_distribution/delegated_subtasks.py`::`DelegatedSubtaskInvocation`<br>`agent_distribution/multi_agent_coordination.py`::`CoordinationDelegation` |
| 4 | 2 | S2, S3 | `agents/authoring/llm_router.py`::`LlmStepResult`<br>`contracts/step_llm_router_port.py`::`LlmStepResultPort` |
| 5 | 2 | S2 | `applications/_shared/application_decision_composition.py`::`ApplicationDecisionWiringSpec`<br>`applications/contracts/environment_profile/sub_profiles.py`::`DecisionFlowProfile` |
| 6 | 2 | S1, S3 | `applications/_shared/orchestration_wiring.py`::`OrchestrationRuntimeSettings`<br>`runtime/execution/host_orchestration_planner_classifier_wiring.py`::`OrchestrationRuntimeSettings` |
| 7 | 2 | S1, S3 | `applications/_shared/orchestration_wiring.py`::`OrchestrationWiringContext`<br>`runtime/execution/host_orchestration_planner_classifier_wiring.py`::`OrchestrationWiringContext` |
| 8 | 2 | S3 | `applications/_shared/production_queue_resolver.py`::`CeleryQueueEnvConfig`<br>`integrations/providers/message_bus/celery/config.py`::`CeleryIntegrationConfig` |
| 9 | 2 | S2 | `applications/contracts/capability_dependency/validation.py`::`CapabilityDependencyDegradationEvidence`<br>`applications/contracts/capability_dependency/validation.py`::`CapabilityDependencyFailureEvidence` |
| 10 | 2 | S2 | `applications/contracts/capability_health/fact.py`::`CapabilityHealthReason`<br>`applications/contracts/capability_health/safe_views.py`::`SafeCapabilityHealthReasonView` |
| 11 | 2 | S1, S2, S3 | `applications/contracts/environment_profile/sub_profiles.py`::`ApplicationSecurityProfile`<br>`contracts/host_profile_slices.py`::`ApplicationSecurityProfile` |
| 12 | 3 | S2, S3 | `applications/contracts/environment_profile/sub_profiles.py`::`ContextDecisionProfile`<br>`context/contracts.py`::`ContextDecisionSnapshot`<br>`contracts/host_profile_slices.py`::`ContextDecisionProfile` |
| 13 | 2 | S1, S2, S3 | `applications/contracts/environment_profile/sub_profiles.py`::`ContextProfile`<br>`contracts/host_profile_slices.py`::`ContextProfile` |
| 14 | 2 | S1, S2, S3 | `applications/contracts/environment_profile/sub_profiles.py`::`EvaluationProfile`<br>`contracts/host_profile_slices.py`::`EvaluationProfile` |
| 15 | 2 | S1, S2, S3 | `applications/contracts/environment_profile/sub_profiles.py`::`ExecutionBoundaryExportProfile`<br>`contracts/host_profile_slices.py`::`ExecutionBoundaryExportProfile` |
| 16 | 2 | S1, S2, S3 | `applications/contracts/environment_profile/sub_profiles.py`::`GuardrailProfile`<br>`contracts/host_profile_slices.py`::`GuardrailProfile` |
| 17 | 2 | S1, S2, S3 | `applications/contracts/environment_profile/sub_profiles.py`::`OrchestrationProfile`<br>`contracts/host_profile_slices.py`::`OrchestrationProfile` |
| 18 | 2 | S1, S2, S3 | `applications/contracts/environment_state.py`::`SandboxIsolationRef`<br>`contracts/task_environment_state.py`::`SandboxIsolationRef` |
| 19 | 2 | S1, S2, S3 | `applications/contracts/environment_state.py`::`WorkspaceIsolationRef`<br>`contracts/task_environment_state.py`::`WorkspaceIsolationRef` |
| 20 | 2 | S2 | `applications/contracts/profile_resolution/decision.py`::`DegradedCapability`<br>`applications/contracts/profile_resolution/decision.py`::`ProfileDependencyFailure` |
| 21 | 2 | S2 | `applications/contracts/profile_resolution/decision.py`::`ProfileLayerResolution`<br>`applications/contracts/profile_resolution/delta.py`::`ProfileLayerInput` |
| 22 | 2 | S3 | `autonomous_work/repository.py`::`AutonomousWorkRepositoryCapabilities`<br>`collaborative_work/repository.py`::`CollaborativeWorkRepositoryCapabilities` |
| 23 | 2 | S3 | `codecraft/contracts.py`::`CodeCraftRunInput`<br>`tools/providers/codecraft/contracts.py`::`CodeCraftRunToolInput` |
| 24 | 2 | S2, S3 | `context/contracts.py`::`ContextBudgetSnapshot`<br>`contracts/context_budget.py`::`ContextBudgetPolicy` |
| 25 | 2 | S3 | `context/source_inputs.py`::`ContextPolicyOverlayInput`<br>`runtime/architecture/prompt_policy_overlay.py`::`PolicyOverlayFragment` |
| 26 | 3 | S2, S3 | `contracts/admitted_root_governance_identity.py`::`AdmittedRootGovernanceIdentity`<br>`contracts/autonomous_work/principal_binding.py`::`ResolvedWorkerPrincipal`<br>`runtime/governance/active_execution_governance_identity.py`::`ActiveExecutionGovernanceIdentity` |
| 27 | 2 | S2 | `contracts/autonomous_work/worker_qualified_capability_resume.py`::`WorkerQualifiedCapabilityExecutionRequest`<br>`contracts/execution/qualified_capability_execution_dispatch.py`::`QualifiedCapabilityExecutionDispatchRequest` |
| 28 | 2 | S2 | `contracts/context_view_source_ports.py`::`ContextViewSourceRequestIdentityView`<br>`contracts/context_view_source_ports.py`::`_ContextViewSourceRequestBase` |
| 29 | 2 | S2 | `contracts/decision_record.py`::`AuthoritativeAcceptedDecision`<br>`contracts/decision_record.py`::`CandidateDecision` |
| 30 | 2 | S2 | `contracts/decision_structural_validation.py`::`StructuralValidationFailure`<br>`contracts/evidence_verification.py`::`EvidenceVerificationFailure` |
| 31 | 2 | S2, S3 | `contracts/diagnostic_extension_evidence.py`::`DiagnosticEvidenceScope`<br>`runtime/diagnostics/decision_context_provider.py`::`DecisionContextLookupScope` |
| 32 | 2 | S2 | `contracts/domain_verification.py`::`DomainVerificationIndependenceConfig`<br>`contracts/semantic_verification.py`::`SemanticVerificationIndependenceConfig` |
| 33 | 2 | S2 | `contracts/enterprise_reliability/reconciliation_evidence.py`::`ExternalEffectEvidenceOperationLink`<br>`contracts/enterprise_reliability/reconciliation_execution.py`::`ReconciliationProbeRequest` |
| 34 | 7 | S2 | `contracts/execution_artifact_read.py`::`ExecutionArtifactExecutionScope`<br>`contracts/execution_scope_identity.py`::`ExecutionScopeIdentity`<br>`contracts/external_work_runtime_read.py`::`ExternalWorkRuntimeExecutionScope`<br>`contracts/memory_runtime_read.py`::`MemoryRuntimeExecutionScope`<br>`contracts/model_runtime_read.py`::`ModelRuntimeExecutionScope`<br>`contracts/runtime_inspection/sources.py`::`RuntimeInspectionExecutionScope`<br>`contracts/tool_runtime_read.py`::`ToolRuntimeExecutionScope` |
| 35 | 2 | S1, S2, S3 | `contracts/execution_budget_ledger_port.py`::`ExecutionBudgetReservationGrant`<br>`runtime/execution/budget/models.py`::`ExecutionBudgetReservationGrant` |
| 36 | 7 | S2, S3 | `contracts/execution_continuation.py`::`ExecutionContinuationIdentity`<br>`contracts/execution_evidence/boundary_event.py`::`ExecutionIdentitySection`<br>`contracts/execution_provenance.py`::`ExecutionProvenanceRef`<br>`runtime/background_execution/identity_types.py`::`PersistedBackgroundExecutionIdentity`<br>`runtime/events/runtime_event_identity.py`::`RuntimeEventIdentityKwargs`<br>`runtime/execution/identity_authority.py`::`BackgroundTransportIdentity`<br>`runtime/security/security_audit_trail.py`::`_TenantStream` |
| 37 | 2 | S2, S3 | `contracts/execution_identity_authority.py`::`MintedExecutionIdentity`<br>`runtime/execution/identity_authority.py`::`RootTaskIdentity` |
| 38 | 2 | S2, S3 | `contracts/execution_integration_configuration_provenance.py`::`ConfiguredIntegrationProvenanceSlice`<br>`integrations/contracts/existing_capability_configuration.py`::`ConfiguredCapabilityBinding` |
| 39 | 2 | S2, S3 | `contracts/execution_lineage.py`::`ExecutionLineageAttemptScope`<br>`runtime/observability/causal_evidence_legacy.py`::`LegacyRuntimeExecutionRef` |
| 40 | 2 | S2, S3 | `contracts/execution_lineage.py`::`ExecutionLineageRunScope`<br>`runtime/diagnostics/diagnostic_subject.py`::`ExecutionDiagnosticSubjectRef` |
| 41 | 4 | S2, S3 | `contracts/functional_evidence/correlation.py`::`FunctionalEvidenceExecutionCorrelation`<br>`contracts/functional_evidence/models.py`::`PipelineEvidenceScope`<br>`contracts/platform_causal_evidence.py`::`RuntimeExecutionRef`<br>`runtime/background_execution/bootstrap.py`::`BackgroundExecutionIdentity` |
| 42 | 2 | S2 | `contracts/historical_reconstruction.py`::`ExecutionHistoricalReconstructionRequest`<br>`contracts/historical_reconstruction.py`::`HistoricalReconstructionBasis` |
| 43 | 5 | S2, S3 | `contracts/persisted_run_trace.py`::`PersistedTraceArtifactRef`<br>`contracts/shared_context.py`::`SharedArtifactRef`<br>`contracts/tracing/events.py`::`TraceArtifactRef`<br>`runtime/nexus/context/shared_task_context.py`::`SharedArtifactEntry`<br>`runtime/nexus/tracing/persistence_models.py`::`SerializedArtifactRef` |
| 44 | 3 | S2, S3 | `contracts/persisted_run_trace.py`::`RunSummary`<br>`debug/models.py`::`RunSummaryItem`<br>`tools/providers/harness/contracts.py`::`HarnessRunSummaryOutput` |
| 45 | 2 | S2 | `contracts/preventive/actions/admission.py`::`PreventiveActionAdmissionContext`<br>`contracts/self_healing/governance.py`::`SelfHealingAdmissionContext` |
| 46 | 2 | S2 | `contracts/runtime_inspection/sections.py`::`RuntimeInspectionToolInvocation`<br>`contracts/tool_runtime_read.py`::`ToolRuntimeInvocationRecord` |
| 47 | 2 | S2 | `contracts/self_healing/context.py`::`SelfHealingHistoricalOutcome`<br>`contracts/self_healing/quality.py`::`SelfHealingStrategyQualityProfile` |
| 48 | 3 | S2 | `contracts/self_healing/knowledge_evolution/governance/audit_query.py`::`StrategyKnowledgeChangeRecordQuery`<br>`contracts/self_healing/knowledge_evolution/governance/audit_query.py`::`StrategyKnowledgeUpdatedEventQuery`<br>`contracts/self_healing/knowledge_evolution/query.py`::`StrategyKnowledgeRevisionQuery` |
| 49 | 2 | S2 | `contracts/self_healing/knowledge_evolution/metrics.py`::`StrategyMetricScope`<br>`contracts/self_healing/knowledge_evolution/query.py`::`StrategyKnowledgeProfileQuery` |
| 50 | 2 | S2 | `contracts/skills/marketplace_lifecycle_handoff.py`::`SkillLifecycleHandoffPayload`<br>`contracts/tools/marketplace_lifecycle_handoff.py`::`ToolLifecycleHandoffPayload` |
| 51 | 3 | S2, S3 | `debug/integration_health_debug_router.py`::`IntegrationHealthItem`<br>`integrations/contracts/base.py`::`HealthStatus`<br>`tools/providers/health/contracts.py`::`HealthStatusOutput` |
| 52 | 2 | S3 | `debug/models.py`::`DeliveryReceiptItem`<br>`runtime/notifications/deliveries/delivery_ledger.py`::`DeliveryReceipt` |
| 53 | 2 | S2 | `hosting/contracts/lifecycle.py`::`HostedApplicationShutdownRequestSnapshot`<br>`hosting/control.py`::`HostedApplicationRestartRequestSnapshot` |
| 54 | 3 | S4 | `integrations/_shared/p4/configs.py`::`OpenSearchIntegrationConfig`<br>`integrations/providers/observability_backend/elasticsearch/config.py`::`ElasticsearchIntegrationConfig`<br>`integrations/providers/observability_backend/opensearch/config.py`::`OpenSearchIntegrationConfig` |
| 55 | 3 | S2, S3 | `integrations/contracts/ci_cd.py`::`CheckSuiteRecord`<br>`tools/providers/platform/contracts.py`::`PlatformCheckSuiteOutput`<br>`tools/providers/platform/contracts.py`::`PlatformWorkflowRunOutput` |
| 56 | 2 | S2, S3 | `integrations/contracts/crm.py`::`CrmAccount`<br>`tools/providers/crm/contracts.py`::`CrmAccountOutput` |
| 57 | 2 | S2 | `integrations/contracts/existing_capability_configuration.py`::`ExistingCapabilityIntegrationTarget`<br>`integrations/contracts/scoped_integration_adaptation.py`::`ScopedIntegrationAdaptationTarget` |
| 58 | 2 | S2, S3 | `integrations/contracts/feature_flag.py`::`FeatureFlagEvaluation`<br>`tools/providers/platform/contracts.py`::`PlatformFeatureFlagOutput` |
| 59 | 2 | S2, S3 | `integrations/contracts/identity_provider.py`::`IdentityTenant`<br>`tools/providers/identity/contracts.py`::`IdentityTenantOutput` |
| 60 | 2 | S2, S3 | `integrations/contracts/issue_tracker.py`::`IssueRecord`<br>`tools/providers/jira/contracts.py`::`JiraIssueOutput` |
| 61 | 2 | S2, S3 | `integrations/contracts/notification_message.py`::`NotificationMessage`<br>`tools/providers/notify/contracts.py`::`NotifySendInput` |
| 62 | 2 | S2, S3 | `integrations/contracts/security_scanner.py`::`ScanFinding`<br>`tools/providers/security/contracts.py`::`SecurityFindingOutput` |
| 63 | 2 | S2, S3 | `integrations/contracts/wiki_knowledge.py`::`WikiPageRecord`<br>`tools/providers/confluence/contracts.py`::`ConfluencePageOutput` |
| 64 | 2 | S2, S3 | `integrations/contracts/workflow_orchestrator.py`::`WorkflowRunStatus`<br>`tools/providers/workflow/contracts.py`::`WorkflowPollOutput` |
| 65 | 2 | S4 | `integrations/providers/delegated_execution/subprocess/protocol.py`::`WorkerExecuteResult`<br>`integrations/providers/delegated_execution/subprocess/provider.py`::`SubprocessEchoResult` |
| 66 | 2 | S4 | `integrations/providers/issue_tracker/jira/config.py`::`JiraIntegrationConfig`<br>`integrations/providers/wiki_knowledge/confluence/config.py`::`ConfluenceIntegrationConfig` |
| 67 | 2 | S3 | `integrations/providers/issue_tracker/jira/knowledge_read.py`::`JiraKnowledgeUser`<br>`runtime/vendor_knowledge/jira_indexed_materializers.py`::`_JiraUserRecord` |
| 68 | 2 | S4 | `integrations/providers/observability_backend/braintrust/config.py`::`BraintrustIntegrationConfig`<br>`integrations/providers/observability_backend/langsmith/config.py`::`LangSmithIntegrationConfig` |
| 69 | 2 | S4 | `integrations/providers/relational_store/postgresql/bundle.py`::`_PostgreSQLAutonomousWorkMaterializer`<br>`integrations/providers/relational_store/postgresql/bundle.py`::`_PostgreSQLCollaborativeWorkMaterializer` |
| 70 | 2 | S4 | `integrations/providers/search_provider/bing/web_client.py`::`BingWebProvider`<br>`integrations/providers/search_provider/google_cse/web_client.py`::`GoogleCSEProvider` |
| 71 | 2 | S4 | `llm_adapters/providers/vllm_diagnostics.py`::`VllmMetricDeltas`<br>`llm_adapters/providers/vllm_diagnostics.py`::`VllmMetricsSnapshot` |
| 72 | 2 | S3 | `llm_adapters/registry/failover_adapter.py`::`LLMRoutingAttemptRecord`<br>`runtime/nexus/tracing/adapters/llm_routing_attempt.py`::`LLMRoutingAttemptDiagV1` |
| 73 | 2 | S4 | `llm_adapters/routing/builtin_rules.py`::`AlwaysRule`<br>`llm_adapters/routing/builtin_rules.py`::`ModelHintPresentRule` |
| 74 | 2 | S4 | `llm_adapters/routing/builtin_rules.py`::`BudgetAboveRule`<br>`llm_adapters/routing/builtin_rules.py`::`BudgetBelowRule` |
| 75 | 2 | S4 | `llm_adapters/routing/builtin_rules.py`::`CompositeAllRule`<br>`llm_adapters/routing/builtin_rules.py`::`CompositeAnyRule` |
| 76 | 2 | S4 | `llm_adapters/routing/builtin_rules.py`::`TaskClassNotInRule`<br>`llm_adapters/routing/builtin_rules.py`::`TaskClassRule` |
| 77 | 2 | S2 | `memory/contracts/long_horizon_memory.py`::`CanonicalMemorySourceSnapshot`<br>`memory/contracts/long_horizon_memory.py`::`LongHorizonCompactionSource` |
| 78 | 4 | S2, S3 | `memory/session_turn_index_service.py`::`_BoundVectorScope`<br>`rag/graph/contracts/graph_store.py`::`GraphScope`<br>`rag/graph/indexer/validation.py`::`GraphDocumentScope`<br>`rag/vectorstore/contracts/native_vectorstore.py`::`VectorStoreScope` |
| 79 | 2 | S4 | `model_inference/contracts.py`::`VisionDetection`<br>`model_inference/contracts.py`::`VisionSegment` |
| 80 | 3 | S4 | `model_inference/execution/jobs.py`::`ModalityDetectJob`<br>`model_inference/execution/jobs.py`::`ModalityOcrJob`<br>`model_inference/execution/jobs.py`::`ModalitySegmentJob` |
| 81 | 5 | S2, S3 | `queueing/contracts/task_queue.py`::`TaskHandle`<br>`tools/providers/message_bus/contracts.py`::`MessageBusCancelInput`<br>`tools/providers/message_bus/contracts.py`::`MessageBusEnqueueOutput`<br>`tools/providers/message_bus/contracts.py`::`MessageBusGetResultInput`<br>`tools/providers/message_bus/contracts.py`::`MessageBusGetStatusInput` |
| 82 | 2 | S2, S3 | `queueing/contracts/task_queue.py`::`TaskSummary`<br>`tools/providers/message_bus/contracts.py`::`MessageBusTaskSummaryOutput` |
| 83 | 2 | S3 | `queueing/worker/retry_event.py`::`RetryEvent`<br>`runtime/nexus/tracing/queue/retry_attempt.py`::`RetryAttemptDiagnosticPayload` |
| 84 | 2 | S3 | `runtime/architecture/cost_forecast.py`::`CostForecastPoint`<br>`tools/providers/cost/contracts.py`::`CostForecastPointOutput` |
| 85 | 2 | S4 | `runtime/diagnostics/diagnostic_scope_discovery_models.py`::`DiagnosticScopeDiscoveryResult`<br>`runtime/diagnostics/diagnostic_scope_discovery_provider.py`::`DiagnosticScopeProviderResult` |
| 86 | 2 | S4 | `runtime/diagnostics/problem_grouping.py`::`DeterministicSignalFindingSignature`<br>`runtime/diagnostics/signal_diagnostic_assessment.py`::`SignalDiagnosticFinding` |
| 87 | 2 | S4 | `runtime/diagnostics/problem_list_index_reconciliation.py`::`ProblemListProjectionTelemetry`<br>`runtime/diagnostics/problem_list_index_reconciliation.py`::`ProblemListProjectionTelemetrySnapshot` |
| 88 | 2 | S4 | `runtime/events/payloads/canonical.py`::`AgentSelectionPayloadV1`<br>`runtime/nexus/agent_router.py`::`AgentRouteSelection` |
| 89 | 2 | S4 | `runtime/evidence/obligation_derivation.py`::`_CanonicalIndexedRuleParametersV1`<br>`runtime/evidence/obligation_derivation_contracts.py`::`RequireIndexedEvidenceRuleParametersV1` |
| 90 | 2 | S4 | `runtime/execution/budget/ledger.py`::`_ReservationRecord`<br>`runtime/execution/budget/snapshot.py`::`PersistedBudgetRecord` |
| 91 | 4 | S4 | `runtime/execution/delegated_execution/invariants/rules.py`::`DelegatedCorrelationImmutableRule`<br>`runtime/execution/delegated_execution/invariants/rules.py`::`DelegatedNoCorrelationFallbackSynthesisRule`<br>`runtime/execution/delegated_execution/invariants/rules.py`::`DelegatedProviderNoCanonicalIdentityOwnershipRule`<br>`runtime/execution/delegated_execution/invariants/rules.py`::`DelegatedReattachNoNewWorkRule` |
| 92 | 3 | S4 | `runtime/execution/invariants/rules.py`::`ExecutionCanonicalIdentityAuthorityRule`<br>`runtime/execution/invariants/rules.py`::`ExecutionCanonicalLifecycleOwnerRule`<br>`runtime/execution/invariants/rules.py`::`ExecutionNoSupportedBypassRule` |
| 93 | 2 | S4 | `runtime/nexus/errors/declarative_policy_violation_error.py`::`DeclarativePolicyHitlRequiredError`<br>`runtime/nexus/errors/declarative_policy_violation_error.py`::`DeclarativePolicyViolationError` |
| 94 | 2 | S4 | `runtime/nexus/tracing/plan/dynamic_engine_plan_produced.py`::`PlannerDynamicEnginePlanProducedDiagV1`<br>`runtime/nexus/tracing/plan/static_engine_plan_produced.py`::`PlannerStaticEnginePlanProducedDiagV1` |
| 95 | 2 | S4 | `runtime/notifications/templates/hitl.py`::`HitlNotificationContent`<br>`runtime/notifications/templates/partial_result.py`::`PartialResultNotificationContent` |
| 96 | 2 | S4 | `runtime/observability/modality_counters.py`::`ModalityInvocationCounters`<br>`runtime/observability/modality_metrics.py`::`ModalityMetricsPayload` |
| 97 | 2 | S4 | `runtime/organization/organization_profile_instructions_service.py`::`OrgProfileInstructionsConfig`<br>`runtime/user_profile/user_profile_instructions_service.py`::`UserProfileInstructionsConfig` |
| 98 | 2 | S4 | `runtime/prediction/analyzers/failure_pattern.py`::`FailurePatternAnalyzer`<br>`runtime/prediction/analyzers/latency_trend.py`::`LatencyTrendAnalyzer` |
| 99 | 2 | S4 | `runtime/prediction/governance/prediction_governance_layer.py`::`PredictionGovernanceResult`<br>`runtime/prediction/prediction_engine.py`::`PredictionEngineResult` |
| 100 | 2 | S4 | `tools/providers/gitlab/contracts.py`::`GitLabCreateIssueInput`<br>`tools/providers/issues/contracts.py`::`IssuesCreateIssueInput` |
| 101 | 2 | S4 | `tools/providers/hitl/contracts.py`::`HitlListForTaskOutput`<br>`tools/providers/hitl/contracts.py`::`HitlListPendingOutput` |
| 102 | 2 | S4 | `tools/providers/interaction/contracts.py`::`InteractionPostReplyOutput`<br>`tools/providers/notify/contracts.py`::`NotifySendOutput` |
| 103 | 2 | S4 | `tools/providers/ml/contracts.py`::`MlExplainInput`<br>`tools/providers/ml/contracts.py`::`MlPredictInput` |
| 104 | 2 | S4 | `tools/providers/observability/contracts.py`::`LogsSearchOutput`<br>`tools/providers/observability/contracts.py`::`LogsTailOutput` |
| 105 | 2 | S4 | `tools/providers/rag/graph_maintenance_contracts.py`::`RagScheduleGraphMaintenanceJobOutput`<br>`tools/providers/rag/ingest_contracts.py`::`RagScheduleIngestJobOutput` |
| 106 | 2 | S4 | `tools/providers/rag/lifecycle_contracts.py`::`RagDeleteDocumentsOutput`<br>`tools/providers/vector_store/contracts.py`::`VectorStoreDeleteOutput` |
| 107 | 2 | S4 | `tools/providers/rag/list_collections_contracts.py`::`RagListCollectionsOutput`<br>`tools/providers/vector_store/contracts.py`::`VectorStoreListCollectionsOutput` |
| 108 | 2 | S4 | `tools/providers/records/contracts.py`::`RecordsDocumentOutput`<br>`tools/providers/records/contracts.py`::`RecordsPutInput` |
| 109 | 3 | S4 | `tools/providers/vision/contracts.py`::`VisionDetectInput`<br>`tools/providers/vision/contracts.py`::`VisionOcrRegionsInput`<br>`tools/providers/vision/contracts.py`::`VisionSegmentInput` |
| 110 | 2 | S4 | `tools/providers/workflow/contracts.py`::`WorkflowRunSummaryOutput`<br>`tools/providers/workflow/contracts.py`::`WorkflowTriggerOutput` |
| 111 | 2 | S4 | `tools/providers/workspace/contracts.py`::`WorkspaceExportArtifactInput`<br>`tools/providers/workspace/contracts.py`::`WorkspaceImportArtifactInput` |
