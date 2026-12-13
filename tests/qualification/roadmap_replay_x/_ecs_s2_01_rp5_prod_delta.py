# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP5 production delta dispositions: every stale row head and every unrowed production path.

Measured with the gate's own functions (``_row_head_freshness.latest_change_commits``,
``row_head_freshness_violations``, ``rows_missing_for_changed_paths``) at the fixed base below: 22 paths whose row
head did not contain their latest change and 31 paths without any row. Each row names the causing pull request, the
semantic change read from the real diff since the previous row head (or since the window base for a path without a
row), and a witness test file that exercises it. A path without a witness test says so in its row and is listed in
``REPIN_5.md`` as a finding; no witness was invented.
"""

from __future__ import annotations

from typing import Final

# `development` at `65338a36b` (#1811, ECS-X-PRODV-R5), the fixed base of ECS-S2-01-RP5. It contains the latest
# change of each path below (the causing commits are named per row). Path-exact; not an independent replay.
ECS_S2_01_RP5_QUALIFICATION_HEAD: Final[str] = "65338a36bdff5943dd4535dfab10ea2a8efa6eb0"

_SERVING: Final[str] = "tests/unit/architecture/test_afs_w3_23_serving_classification.py"
_NT13: Final[str] = "tests/unit/applications/test_nt13_unconsumed_profile_values_refused.py"
_DEPLOY: Final[str] = "tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py"
_AUDIT: Final[str] = "tests/unit/applications/test_rw_supply_host_strict_security_composition.py"
_CTX_POSTURE: Final[str] = "tests/unit/agents/test_uaep_executor_context_assembly_posture.py"
_SANDBOX: Final[str] = "tests/unit/agents/test_uaep_executor_sandbox_manager_posture.py"
_R3_POSTURE: Final[str] = "tests/unit/runtime/nexus/test_ecs_x_prodv_r3_posture_and_run_identity.py"
_R5_POSTURE: Final[str] = "tests/unit/runtime/nexus/test_ecs_x_prodv_r5_executor_posture_coverage.py"
_N2_POSTURE: Final[str] = "tests/unit/runtime/nexus/test_ecs_s5_27_n2_posture_rows.py"
_FC1: Final[str] = "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py"
_RR: Final[str] = "tests/unit/runtime/nexus/test_routing_hooks_through_evidence_wrapper.py"
_WA: Final[str] = "tests/unit/runtime/architecture/test_wa_boundary_inversion_gate.py"
_WA_PORT: Final[str] = "tests/unit/applications/test_wa_wiring_port_inversion.py"
_TENANT_ENV: Final[str] = "tests/unit/runtime/execution/test_runtime_request_tenant_envelope.py"
_R6B: Final[str] = "tests/unit/agents/test_runtime_context_lifecycle_r6b.py"
_UCA6C: Final[str] = "tests/unit/autonomous_work/test_uca6c_r6_r5_8_r2_h1_r1_production_composition_contract.py"
_CAPACITY: Final[str] = "tests/unit/runtime/architecture/test_ee_b1_2_capacity_concurrency.py"
_CHILD_DL: Final[str] = "tests/unit/runtime/execution/deadline_authority/test_harness_02_r1a_qualification.py"
_ALIAS: Final[str] = "tests/qualification/pdc_x/p6_repair/test_p6r_trace_alias_callers.py"
_TERMINAL: Final[str] = "tests/unit/runtime/nexus/tools/test_tool_life_x_p6_terminal_classification_symmetry.py"
_XP01: Final[str] = "tests/unit/runtime/task/test_root_execution_port.py"
_XP01_ADAS: Final[str] = "tests/integration/runtime/adaptive/agent_design_search/test_production_execution_path.py"
_XP02: Final[str] = "tests/unit/runtime/adaptive/agent_design_search/test_ahs_xp_02_aggregate_accounting.py"
_XP03_PORT: Final[str] = "tests/unit/memory/test_trusted_experience_port.py"
_XP03_STORE: Final[str] = "tests/unit/memory/test_sqlite_trusted_experience_store.py"
_XP03_ADAS: Final[str] = "tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py"
_XP04: Final[str] = "tests/unit/runtime/adaptive/test_promotion_authority_decision.py"
_XP05: Final[str] = "tests/unit/runtime/adaptive/test_profile_promotion_evidence_xp05.py"
_XP05_W6: Final[str] = "tests/unit/runtime/adaptive/agent_design_search/test_w6_promotion.py"

_P41: Final[str] = (
    "AFS-W2-08-P41 #1808 (import hygiene of runtime/execution: function-local imports moved to module level, "
    "typing and formatting only)"
)

ECS_S2_01_RP5_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    # --- #1780 AFS-W3-23-P3 (3b0c8e485): serving classification, strict development serving, unwired queue worker
    (
        "intergrax/applications/_shared/development_serving_guard.py",
        "AFS-W3-23-P3 #1780 (new module): refuse_strict_development_serving raises DevelopmentServingRefusedError "
        "when the execution mode of a development or example entrypoint is STRICT and names run_hosted_application "
        "as the strict serving path; other modes pass",
        _SERVING,
    ),
    (
        "intergrax/applications/_shared/unwired_queue_worker_refusal.py",
        "AFS-W3-23-P3 #1780 (new module): refuse_unwired_queue_worker raises UnwiredQueueWorkerConfigurationError "
        "only when production_mode and include_queue_worker are both true (a host that composes no queue worker "
        "would otherwise ignore the setting silently); it names the setting; lab and false settings pass",
        _SERVING,
    ),
    (
        "intergrax/applications/harness/app.py",
        "AFS-W3-23-P3 #1780: HarnessApplication.serve calls refuse_strict_development_serving with its execution "
        "mode before build_fastapi and uvicorn.run, so a strict harness application is refused instead of served "
        "without the hosted runtime invariants; non-strict serving is unchanged",
        _SERVING,
    ),
    (
        "applications/lab_application/host/main.py",
        "AFS-W3-23-P3 #1780: the lab host module builds LabApplicationSettings.from_env() once, refuses a strict "
        "environment profile at import (refuse_strict_development_serving) and passes the settings to "
        "create_lab_application; the direct uvicorn.run of this module is development serving only",
        _SERVING,
    ),
    (
        "applications/research_application/host/factory.py",
        "AFS-W3-23-P3 #1780: create_research_backend_app calls refuse_unwired_queue_worker "
        "(RESEARCH_INCLUDE_QUEUE_WORKER) right after production_mode is derived and before "
        "require_research_orchestration_llm_profile (the order of the two checks changed); strict hosts refuse "
        "include_queue_worker=true because the host wires no queue worker",
        _SERVING,
    ),
    (
        "applications/governed_contractor_application/host/factory.py",
        "AFS-W3-23-P3 #1780: create_governed_contractor_backend_app calls refuse_unwired_queue_worker "
        "(GOVERNED_CONTRACTOR_INCLUDE_QUEUE_WORKER) once production_mode is derived; a strict host with the "
        "setting true is refused because the host wires no queue worker",
        _SERVING,
    ),
    (
        "applications/governed_contractor_application/.env.example",
        "AFS-W3-23-P3 #1780: the example default GOVERNED_CONTRACTOR_INCLUDE_QUEUE_WORKER changes from true to "
        "false so that the example file matches the new strict refusal. NO WITNESS TEST reads this example "
        "file; the refusal itself is tested through the factory (finding in REPIN_5.md); the file is the "
        "witness for the value only by reading",
        f"{_SERVING} (refusal only; no test reads the example value)",
    ),
    # --- #1788 AFS-W3-23-P4 (9fbd1768d): NT-13 unconsumed profile values, business agent deployment key
    (
        "intergrax/applications/_shared/unconsumed_profile_value_admission.py",
        "AFS-W3-23-P4 #1788 (new module): assert_profile_values_have_a_consumer raises UnconsumedProfileValueError "
        "on a fail-closed composition (wiring_fails_closed) when the profile asks for delegated invocation "
        "correlation durability REQUIRED, tenant fairness quotas or an enabled business outcome webhook, none of "
        "which has a production consumer; neutral values and the lab posture are unchanged",
        _NT13,
    ),
    (
        "intergrax/applications/_shared/environment_wiring.py",
        "AFS-W3-23-P4 #1788: wire_application_environment calls assert_profile_values_have_a_consumer(env) as its "
        "first statement, before the tenant is normalised or anything is composed",
        _NT13,
    ),
    (
        "intergrax/applications/contracts/business_agent_deployment.py",
        "AFS-W3-23-P4 #1788 (new module): BusinessAgentDeployment (frozen, extra=forbid) owns the key "
        "business_agents_deploy_enabled that rides as an extra entry on the generic HostDeploymentProfile; "
        "from_host_deployment validates every business_agents_ key (an unknown key fails closed, absent means "
        "disabled), to_host_deployment writes it back as a flat product-owned entry",
        _DEPLOY,
    ),
    (
        "intergrax/applications/_shared/business_agent_deploy_wiring.py",
        "AFS-W3-23-P4 #1788: resolve_business_agent_deploy_wiring reads the enable flag through "
        "BusinessAgentDeployment.from_host_deployment instead of the typed field of HostDeploymentProfile; "
        "Callable now comes from collections.abc; the result for an enabled or disabled product profile is "
        "unchanged",
        _DEPLOY,
    ),
    (
        "intergrax/applications/contracts/environment_profile/sub_profiles.py",
        "AFS-W3-23-P4 #1788: HostDeploymentProfile loses its typed field business_agents_deploy_enabled (the "
        "model keeps extra=allow; the key is now application-owned, see business_agent_deployment.py). A caller "
        "that read the attribute directly no longer finds a declared field (observed, not a product fix here)",
        _NT13,
    ),
    (
        "intergrax/applications/contracts/environment_profile/presets.py",
        "AFS-W3-23-P4 #1788: build_harness_production_defaults sets delegated_invocation_correlation_durability to "
        "DISABLED; build_product_defaults no longer requests REQUIRED durability or tenant_fairness_quotas_enabled "
        "(no production consumer, NT-13) and builds its deployment through _business_agents_deployment(), which "
        "keeps business agent deployment on via BusinessAgentDeployment",
        f"{_NT13}; {_DEPLOY}",
    ),
    # --- #1809 AFS-W2-03-P13 (74d5e8e7c): durable security audit trail in the product host
    (
        "intergrax/applications/_shared/security_audit_trail_wiring.py",
        "AFS-W2-03-P13 #1809: resolve_security_audit_trail_wiring takes tenant_id; the two bootstrap trail entries "
        "(audit_trail.bootstrap, audit_trail.ready) are written under the host tenant and fall back to "
        "env.profile_id; the docstring states that regions are bookkeeping over one primary evidence-plane trail "
        "(no replication) and that the per-tenant hash chain continues across restarts",
        _AUDIT,
    ),
    (
        "intergrax/applications/_shared/harness_host_runtime.py",
        "AFS-W2-03-P13 #1809: HarnessHostRuntime gains security_audit_trail (SecurityAuditTrailWiring or None); "
        "build_harness_host_runtime computes the audit evidence persistence once, passes it to "
        "assert_product_host_security_configuration and then to resolve_security_audit_trail_wiring with the "
        "resolved tenant, and exposes the wiring only when it is enabled (PRODUCT host with the flag on)",
        _AUDIT,
    ),
    # --- #1808 AFS-W2-08-P41: runtime/execution import hygiene (no behaviour change intended)
    (
        "intergrax/runtime/execution/agent_runtime_context.py",
        f"{_P41}: the imports of ensure_production_run_budget, resolve_yaml_prompt_registry, "
        "register_default_tools, sandbox_availability_provider, materialize_tool_dependency_attempt_boundary, "
        "wire_catalog_tool_planner_if_enabled, SQLiteArtifactStore, scrub_credential_literals, "
        "GovernedArtifactReadPort, the retention helpers, ExecutionArtifactSource, dataclasses.replace and the "
        "artifact enums are module level instead of inside RuntimeContext.build and the artifact helpers; one "
        "type: ignore dropped. Import-time side effect: the module now imports these at import time",
        _FC1,
    ),
    (
        "intergrax/runtime/execution/agent_runtime_io.py",
        f"{_P41}: dict[str, Any] and raw_model_output Any become object, the Any import is dropped, two raise "
        "ValueError statements and one dataclass default are reflowed; messages and the canonical tenant check "
        "are unchanged",
        _TENANT_ENV,
    ),
    (
        "intergrax/runtime/execution/host_runtime_config.py",
        f"{_P41}: Any in RuntimeConfig.context_decision_profile and metadata becomes object and the Any import is "
        "dropped; typing only",
        _FC1,
    ),
    (
        "intergrax/runtime/execution/application_environment_context_composition.py",
        f"{_P41}: materialize_context_plugin_registry is imported at module level next to bootstrap_context_catalog "
        "instead of inside the helper",
        _WA,
    ),
    (
        "intergrax/runtime/execution/environment_orchestration_materialization.py",
        f"{_P41}: MergeStrategy is imported at module level instead of inside "
        "materialize_host_orchestration_backend; the CONCAT default is unchanged",
        _WA_PORT,
    ),
    (
        "intergrax/runtime/execution/lab_reference_agent_runtime.py",
        f"{_P41}: MODALITY_PROFILE_EXTRA_KEY and RuntimePolicyBundle are imported at module level instead of "
        "inside lab_harness_context_from_modality_tooling",
        _RR,
    ),
    (
        "intergrax/runtime/execution/runtime.py",
        f"{_P41}: bind_active_runtime_event_recorder, reset_active_runtime_event_recorder and "
        "RuntimeEventExecutionFailureEvidenceRecorder are imported at module level instead of inside "
        "ExecutionRuntime.execute; the recorder binding and its reset are unchanged",
        _CAPACITY,
    ),
    (
        "intergrax/runtime/execution/suspended_operation/agent_governance_reentry_grant.py",
        f"{_P41}: AgentGovernanceHumanApprovalRequirement is imported at module level, datetime.timezone.utc "
        "becomes datetime.UTC (the same object), two conditions are reflowed; the grant reservation checks "
        "(owner mismatch, lease expiry) are unchanged. NO WITNESS TEST: no test calls "
        "prepare_agent_governance_grant_for_reentry (only import inventories name the module); finding in "
        "REPIN_5.md",
        "none: no test calls prepare_agent_governance_grant_for_reentry (REPIN_5.md finding)",
    ),
    (
        "intergrax/runtime/execution/trace_persistence_models_bridge.py",
        f"{_P41}: the COMPAT-X shim __getattr__ for ArtifactRef is annotated as returning "
        "type[TraceArtifactRef] instead of Any and the typing import is dropped; resolution of the legacy name "
        "is unchanged. The witness reads the source (AST) and does not call the shim; no test resolves "
        "ArtifactRef from this module at runtime (finding in REPIN_5.md)",
        f"{_ALIAS} (static AST witness only)",
    ),
    (
        "intergrax/runtime/execution/worker_qualified_capability_execution_async_adapter.py",
        f"{_P41}: QualifiedCapabilityExecutionDispatchRequest is imported at module level instead of inside the "
        "dispatch method and one condition is reflowed; the dispatch result handling is unchanged",
        _UCA6C,
    ),
    (
        "intergrax/runtime/nexus/engine/runtime_state.py",
        f"{_P41}: RuntimeContext is imported under TYPE_CHECKING instead of at runtime (annotation only), which "
        "removes a runtime import cycle edge; no runtime behaviour",
        _R6B,
    ),
    # --- AHS-XP-01 #1792 (78197ad3d): Execution-owned root execution port and ADAS adapter
    (
        "intergrax/runtime/task/root_execution_port.py",
        "AHS-XP-01 #1792 (new module): CanonicalRootExecutionPort runs one task through the canonical "
        "UnifiedTaskRunner with admission (DefaultRootExecutionAdmission), an optional sandbox requirement and a "
        "per-run budget; run_id is derived from the effective configuration digest and a per-execution nonce "
        "(run_id_bound_to_configuration) and execution_id_for_run maps it to an execution id",
        _XP01,
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/canonical_execution_adapter.py",
        "AHS-XP-01 #1792 (new module): AdasProductionExecution maps the ADAS root execution request and outcome "
        "onto the Execution-owned root execution port (no execution logic in ADAS); "
        "resolve_experiment_bridge selects the injected bridge or the port-backed one",
        _XP01_ADAS,
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        "AHS-XP-01 #1792: W2DesignSearchController takes an optional production_execution next to the optional "
        "experiment_bridge and resolves its bridge through resolve_experiment_bridge",
        _XP01_ADAS,
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AHS-XP-01 #1792 and AHS-XP-02 #1789: AgentDesignSearchController takes an optional production_execution "
        "next to experiment_bridge (resolve_experiment_bridge); #1789 adds an owner default, "
        "OwnerAggregateAccountingAdapter over ExecutionAggregateAccounting(StaticPriceSource()), used by _settings "
        "when no accounting settings are injected: the objective's aggregate limits open the owner scope, so "
        "_reserve and the settle step always account (before, without injected settings they returned the request "
        "unchanged and skipped settle)",
        f"{_XP01_ADAS}; {_XP02}",
    ),
    (
        "intergrax/runtime/execution/child.py",
        "AHS-XP-01 #1792: ChildExecutionRunner narrows the child deadline through "
        "narrow_child_deadline_for_budget(parent deadline, requested_budget=...) instead of reading the wall-time "
        "field in place; imports are regrouped and expressions reflowed; the effective deadline is unchanged",
        _CHILD_DL,
    ),
    (
        "intergrax/runtime/execution/deadline_authority/projection.py",
        "AHS-XP-01 #1792: new narrow_child_deadline_for_budget reads max_wall_time_seconds from the requested "
        "RunBudget (None when no budget) and delegates to narrow_child_deadline_at_utc; RunBudget is imported "
        "under TYPE_CHECKING",
        _CHILD_DL,
    ),
    # --- AHS-XP-02 #1789 (b2d31edc1): execution-owned aggregate accounting
    (
        "intergrax/runtime/execution/budget/aggregate_accounting.py",
        "AHS-XP-02 #1789 (new module): Execution-owned aggregate accounting port and price source: "
        "ExecutionAggregateAccounting opens a scope with limits, reserves, reconciles (and reconciles reported "
        "usage), records model calls as append-only ConsumptionRecord entries and re-derives totals from the "
        "records and the PriceSource (rederive_usage); refusals are typed AccountingRefusal",
        _XP02,
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/owner_accounting_adapter.py",
        "AHS-XP-02 #1789 (new module): OwnerAggregateAccountingAdapter satisfies the ADAS reserving accounting "
        "port by delegation to the owner port (open_scope, reserve, settle, record_model_call, read_usage); it "
        "holds no ledger and maps owner refusals to the ADAS refusal and error types",
        _XP02,
    ),
    # --- AHS-XP-03 #1793 (40b235740): Memory-owned trusted experience port
    (
        "intergrax/memory/contracts/trusted_experience.py",
        "AHS-XP-03 #1793 (new module): contracts of the Memory-owned trusted experience port: scope, publication "
        "request, authorization, record with status, reference and retrieval query, the "
        "TrustedExperiencePort protocol and the typed errors (ExperienceAuthorizationDenied)",
        _XP03_PORT,
    ),
    (
        "intergrax/memory/trusted_experience_service.py",
        "AHS-XP-03 #1793 (new module): InMemoryTrustedExperienceService, deny by default: only a granted "
        "publisher may publish and a refused publication stores nothing; retrieval is bounded to the exact tenant "
        "and workspace and applies trust, freshness and retention (select_references); legal hold suspends use "
        "and blocks deletion",
        _XP03_PORT,
    ),
    (
        "intergrax/memory/stores/sqlite_trusted_experience_store.py",
        "AHS-XP-03 #1793 (new module): SQLiteTrustedExperienceService persists records, publication "
        "authorizations, publisher grants, legal holds and deletions with stdlib sqlite3, every statement keyed "
        "by tenant and workspace; state survives a new instance. It writes persisted rows; the COMPAT-X "
        "version-of-persisted-write finding is in REPIN_5.md",
        _XP03_STORE,
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experience_port_adapter.py",
        "AHS-XP-03 #1793 (new module): PortExperienceMemory is the ADAS production path to the Memory port "
        "(references only; re-corroboration of every retrieved reference); fail closed: a refused publication "
        "raises, a refused or failing retrieval returns an empty truncated recall; "
        "build_default_experience_memory builds it over the port",
        _XP03_ADAS,
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experience_strategy.py",
        "AHS-XP-03 #1793: the strategy and propose_w2_with_experience take an ExperienceRecaller protocol "
        "(recall side only) instead of the concrete AdasExperienceMemory, so the port-backed default and the lab "
        "procedural adapter are both accepted; the recall logic is unchanged",
        _XP03_ADAS,
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py",
        "AHS-XP-03 #1793: docstring only; the store is declared a LAB-only reference index and no production path "
        "may write trusted experience there (the Memory-owned port is the trusted store); no code changed. "
        "No test exercises this docstring (the witness covers the port that replaces the use)",
        f"{_XP03_ADAS} (docstring change: no test)",
    ),
    # --- AHS-XP-04 #1794 (d919674b2): AHI promotion authority integrity
    (
        "intergrax/runtime/adaptive/promotion_authority.py",
        "AHS-XP-04 #1794 (new module): PromotionDecision is the one scope-bound value an apply needs; "
        "issue_promotion_decision re-checks that the gates really passed (gates_actually_passed, not the "
        "package's own passed_all_gates flag), binds the package digest, tenant, task class, artifact type and "
        "version, and requires a recorded human decision when one is required; verify_promotion_decision "
        "re-verifies it at mutation time (a changed package or scope is refused, fail closed)",
        _XP04,
    ),
    (
        "intergrax/runtime/adaptive/adaptation_executor.py",
        "AHS-XP-04 #1794: AdaptationExecutor.decide_promotion issues a PromotionDecision; apply takes an optional "
        "decision (decides itself when none is passed) and verifies it before mutating, replacing the "
        "require_policy_learning_approval call; rollback now requires a scoped expected version "
        "(_require_scoped_version); the gate check uses gates_actually_passed",
        _XP04,
    ),
    # --- AHS-XP-05 #1790 (12cadfc31): stage-aware mandatory evidence for profile promotion
    (
        "intergrax/runtime/adaptive/profile_promotion.py",
        "AHS-XP-05 #1790: adds ProfilePromotionStage and ProfileEvidenceItem, the per-stage mandatory evidence "
        "(shadow: report, rollback plan, change ticket, security adversarial; canary adds shadow evaluation; "
        "production adds canary evaluation), mandatory_evidence_for_stage, attested_evidence_for_stage and three "
        "new evidence bundle fields (security_adversarial_ref, shadow_evaluation_ref, canary_evaluation_ref); "
        "evaluate_profile_promotion derives its missing-evidence reasons from the stage of the target status "
        "(the three old reasons are kept in wording)",
        f"{_XP05}; {_XP05_W6}",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/promotion_evidence.py",
        "AHS-XP-05 #1790: the ADAS mandatory attestation kinds per stage come from the AHI owner "
        "(attested_evidence_for_stage) instead of a local table; a kind that ADAS does not know is reported as a "
        "gap '<name>:unsupported'",
        _XP05_W6,
    ),
    # --- #1800 AFS-W2-03-P7 (a75edf37c): unset sandbox manager in strict posture
    (
        "intergrax/runtime/sandbox/unconfigured_manager.py",
        "AFS-W2-03-P7 #1800 (new module): UnconfiguredSandboxSessionManager is a refusing stand-in that creates "
        "nothing on disk and raises SandboxManagerNotConfiguredError from root, open_or_create, get, "
        "resolve_session, cleanup and cleanup_for_task (dispose_all_active returns 0)",
        _SANDBOX,
    ),
    # --- nexus posture: #1781 (09cba1adb), #1800 (a75edf37c), #1811 (65338a36b), #1795 (02f3d12ac)
    (
        "intergrax/runtime/nexus/posture_contract.py",
        "AFS-W3-23-P2 #1781: adds the runtime-checkable PostureDeclaring protocol and declared_production_mode "
        "(the declared value or a default) and routes require_production_collaborator and effective_posture "
        "through it instead of getattr; ECS-X-PRODV-R5 #1811: adds posture_gaps (router first, then every role "
        "whose collaborator does not declare production_mode True), effective_posture is built on it, and "
        "require_production_collaborator names the roles that are not production when the collaborator reports "
        "posture_gaps",
        f"{_R3_POSTURE}; {_R5_POSTURE}",
    ),
    (
        "intergrax/runtime/nexus/execution/graph_executor.py",
        "AFS-W3-23-P2 #1781: set_retry_policy reads the retry engine posture through declared_production_mode; "
        "ECS-X-PRODV-R5 #1811: GraphExecutor.production_mode is true only when the new posture_gaps property is "
        "empty, and posture_gaps covers router, retry engine, handoff coordinator, agent engine, the UAEP "
        "executor the engine uses and the context manager (before: router, retry engine and handoff only)",
        f"{_R3_POSTURE}; {_R5_POSTURE}",
    ),
    (
        "intergrax/runtime/nexus/agents/agent_engine.py",
        "AFS-W3-23-P2 #1781: the executor posture check reads declared_production_mode(uaep_executor); "
        "ECS-X-PRODV-R5 #1811: AgentEngine exposes a read-only production_mode property (the posture it was "
        "built with)",
        _R5_POSTURE,
    ),
    (
        "intergrax/runtime/nexus/context/context_manager.py",
        "ECS-X-PRODV-R5 #1811: ContextManager declares production_mode (read-only), true only with both a "
        "context engine and an LLM adapter, because only then build_agent_context_async takes the canonical "
        "engine path",
        _R5_POSTURE,
    ),
    (
        "intergrax/runtime/nexus/uaep/uaep_executor.py",
        "AFS-W3-23-P2 #1781: with production_mode and a missing context engine or LLM adapter the executor raises "
        "UAEPBlockedError naming what is missing instead of skipping context assembly; AFS-W2-03-P7 #1800: with "
        "production_mode an unset sandbox_manager becomes UnconfiguredSandboxSessionManager, otherwise the "
        "default SandboxSessionManager as before",
        f"{_CTX_POSTURE}; {_SANDBOX}",
    ),
    (
        "intergrax/runtime/nexus/nexus_loop.py",
        "AFS-W2-03-P7 #1800: with production_mode an unset sandbox_manager becomes "
        "UnconfiguredSandboxSessionManager, otherwise the default SandboxSessionManager as before",
        _SANDBOX,
    ),
    (
        "intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py",
        "AFS-W3-23-P2 #1781: GraphSpecSeedingPlanner.production_mode reads declared_production_mode(inner) is "
        f"True instead of getattr; {_P41}: annotate_plan_coordination_pattern is imported at module level",
        f"{_N2_POSTURE}; {_R3_POSTURE}",
    ),
    (
        "intergrax/runtime/nexus/tools/invoker.py",
        "AFS-W2-03-P6 #1795: RuntimeToolInvoker has one terminal classification helper "
        "(_record_physical_failure_terminal: cooperative cancellation completes the cancel, an uncertain "
        "physical terminal is recorded, otherwise the attempt is marked failed) used by all three failure "
        "branches; the middle branch now also honours a requested cooperative cancellation, which it did not "
        "before",
        _TERMINAL,
    ),
)
