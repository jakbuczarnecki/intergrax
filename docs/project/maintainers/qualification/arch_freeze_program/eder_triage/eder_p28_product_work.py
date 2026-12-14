# ruff: noqa: E501
"""Pre-G2 product check (AFS-W2-03-P28): one verdict per open row whose closure could need a product change.

Checked at development tip 008513a0e676a01de4e548a419035b394460ef28 (candidate stabilization point S).
Tuple: (verdict, evidence, fix, size, freeze relevance, how_checked). fix/size/relevance are empty unless LIVE_PRODUCT
or UNDECIDED. how_checked: RERUN = the named gate or test file was run once at the tip (see EDER_P28_GATE_RUNS.txt);
READ = code read or grepped at the tip; P25 = carried over from the P25 record (base 2b83e2d27) and not re-run.
"""

from __future__ import annotations

FIXED_AT_HEAD = "FIXED_AT_HEAD"
LIVE_PRODUCT = "LIVE_PRODUCT"
NOT_PRODUCT = "NOT_PRODUCT"
UNDECIDED = "UNDECIDED"

P25 = "docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_PRE_G2_CODE_CHECK_AFS_W2_03_P25.md"
NT = "tests/unit/architecture/test_nt_rel_red_first_probes.py"

PW: dict[str, tuple[str, str, str, str, str, str]] = {
    # -- FIXED_AT_HEAD, test or gate re-run at the tip
    "EDER-D-0125": (
        FIXED_AT_HEAD,
        "key moved out of HostDeploymentProfile to intergrax/applications/contracts/business_agent_deployment.py:18,27 (PR #1788, 9fbd1768d); "
        "proof tests/qualification/pdc_x/d4/test_d4_no_product_vocabulary.py + test_host_deployment_profile_business_agents_flag.py",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-D-0127": (
        FIXED_AT_HEAD,
        "intergrax/eval/typed_run.py:84 EvalRunProvenance; tests/qualification/pdc_x/d5/test_d5_contracts.py:142,:161",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-D-0145": (
        FIXED_AT_HEAD,
        "intergrax/runtime/nexus/artifacts/sqlite_artifact_store.py:70; tests/qualification/pdc_x/d8/test_d8_versioning_and_durable_store.py:78",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-D-0146": (
        FIXED_AT_HEAD,
        "retention composed in the Legal and Local Workspace hosts; tests/qualification/pdc_x/d8/test_d8_retention.py:83,:162; other hosts are scoped in AF-PKG2-D03-A1 (recorded, not a defect)",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-D-0147": (
        FIXED_AT_HEAD,
        "tests/qualification/pdc_x/d8/test_d8_collaborative_work_and_bundle.py:145",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-D-0138": (
        FIXED_AT_HEAD,
        "intergrax/runtime/long_running/recurrence.py:25-30,225-243; tests/qualification/pdc_x/d7/test_d7_recurrence.py:284",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-D-0238": (
        FIXED_AT_HEAD,
        "intergrax/runtime/nexus/nexus_loop.py:790,:1208 (commit 2fbd21617); tests/unit/runtime/nexus/test_authoritative_decision_exposure_propagation.py",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-D-0135": (
        FIXED_AT_HEAD,
        "durable audit trail proven by tests/qualification/pdc_x/d6/test_d6_audit_trail_durable.py (the test named by PDC_GAP_REGISTER L120)",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-D-0658": (
        FIXED_AT_HEAD,
        "tests/qualification/pdc_x/d6/test_d6_poisoning_default.py:42,:51,:58,:66 (test_d6_r014_*: missing profile or toggle still enforces the filter; only an explicit False disables it)",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0111": (
        FIXED_AT_HEAD,
        "intergrax/skills/execution_pinning_persistence.py:314,:411 (durability derived from survives_process_restart, strict check); "
        "guard intergrax/skills/execution_pinning_durability.py:36; tests/unit/skills/test_skill_execution_pinning_durability_guard.py",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0112": (
        FIXED_AT_HEAD,
        "scripts/maintenance/check_intergrax_no_applications_imports.py exit 0 at the tip (gate introduced by AFS-W3-01/02/10, 6e3927235, #1497)",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0113": (
        FIXED_AT_HEAD,
        "scripts/maintenance/check_agent_registry_bypass.py exit 0 at the tip",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0114": (
        FIXED_AT_HEAD,
        "scripts/maintenance/check_dependency_ownership.py exit 0 at the tip (core ownership checks pass)",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0115": (
        FIXED_AT_HEAD,
        "scripts/maintenance/check_runtime_event_tenant_propagation.py exit 0 at the tip; the file intergrax/agents/uaep.py named by the finding no longer exists",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0118": (
        FIXED_AT_HEAD,
        "intergrax/runtime/nexus/agent_router.py:47-68,:131-149 (production_mode has no default, first-routable fallback is LAB opt-in and refused with production_mode, event carries fallback_used); "
        "tests/unit/runtime/nexus/test_fc1_agent_router_posture_and_fallback.py",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0126": (
        FIXED_AT_HEAD,
        "intergrax/model_inference/adapters/stub_vision.py:31 emits provenance=VisionResultProvenance.STUB; tests/unit/model_inference/test_fc3_vision_fail_closed.py:158 (test_nt_fc3_vis5_stub_operations_carry_stub_provenance)",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0127": (
        FIXED_AT_HEAD,
        "no ollama SDK import outside intergrax/llm_adapters/providers and intergrax/integrations/providers (grep at the tip); the vendor gates check_agents_no_vendor_sdk_imports.py, check_agents_vendor_imports.py and check_agents_no_tier3_imports.py exit 0. "
        "Residual outside product code: the two agent gate scripts still list no ollama entry (scripts, not a product change)",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0128": (
        FIXED_AT_HEAD,
        "tests/unit/architecture/test_afs_w3_05_selector_fail_closed_matrix.py (AFS-W3-05): unset, empty or unknown embedding, vector store, notification, inbound verifier, guardrail and LLM selectors raise. "
        "Recorded residual: the vision environment selector keeps a documented OpenCV default (asserted by test_afs_w3_05_vision_env_unset_keeps_documented_opencv_default); CONFIG-X scan and OQ-3 label are not product",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0141": (
        FIXED_AT_HEAD,
        "a75edf37c (#1800) refuses an unset sandbox manager in strict UAEP posture; 0102b241d (#1826) logs laboratory posture skips in intergrax/runtime/nexus/uaep/uaep_executor.py; "
        "tests/unit/agents/test_uaep_executor_laboratory_posture_not_silent.py",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0144": (
        FIXED_AT_HEAD,
        "intergrax/runtime/capacity/production_adapters.py:100-120 resolve_kubernetes_backend raises CapacityBackendNotConfiguredError in PRODUCTION posture, in-memory scaler only for CI_DETERMINISTIC; "
        f"{NT}::test_nt_rel_10. ELASTIC doc line 179 is a docs item",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0145": (
        FIXED_AT_HEAD,
        f"{NT}::test_nt_rel_09_kafka_rabbitmq_must_not_be_silently_rewritten_to_eager_celery and test_nt_rel_09_broker_backend_must_not_build_an_eager_memory_worker pass at the tip; eager mode is explicit (intergrax/runtime/task/worker_bootstrap.py:196,:273). Env var documentation is a docs item",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0157": (
        FIXED_AT_HEAD,
        "tests/unit/architecture/test_g01_ebh3_scan_roots.py (the EBH-3 gate scans intergrax, agents and applications; any other root is scanned there as a closed census); no non-test module under agents/ or applications/ imports intergrax.integrations._shared (grep at the tip)",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0178": (
        FIXED_AT_HEAD,
        "intergrax/platform/enterprise_audit/impact_map.py:593 unmapped_product_paths is default-deny (14a85f843, DP-66); tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py::test_unknown_platform_path_fail_closed",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0179": (
        FIXED_AT_HEAD,
        "tests/qualification/ent_audit_x/unit/test_non_certifying_fast_modes.py and tests/qualification/enterprise_campaign/s3_04/test_audit_report_header_truth.py pass at the tip",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0219": (
        FIXED_AT_HEAD,
        "tests/unit/architecture/test_g01_profile_parity.py (PT-G01): every mirrored Tier-0/Tier-3 profile pair has a verified projection with no unmapped field; the per-hub owner statement is a docs item",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0116": (
        FIXED_AT_HEAD,
        "AFS-W3-22-P61 (8f7b2df6b, #1994): intergrax/context/registry.py and intergrax/runtime/execution/context_engine_resolver.py guard engine_ref imports with the host-registered permission; "
        "tests/unit/runtime/execution/test_context_engine_ref_guard.py (Operator Q4 decided the code guard)",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-F-0136": (
        FIXED_AT_HEAD,
        "the default-tenant sites fail closed (AFS-W3-18, f94756388, #1621); tests/unit/applications/test_afs_w3_18_default_tenant_removal.py. "
        "Open parts are not product: the reachability test and the FRZ-TEN-10 scope for reference Tier-3 apps are a test and a decision",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-N-0003": (
        FIXED_AT_HEAD,
        "intergrax/applications/_shared/wiring_posture.py is threaded by the application callers (interaction_wiring, identity_wiring, environment_wiring, guardrail_runtime_bridge, memory_provider_admission and others); "
        "tests/unit/applications/test_a4007_caller_import_refusal.py. The row text keeps A4-007 open as a record",
        "",
        "",
        "",
        "RERUN",
    ),
    "EDER-D-0073": (
        FIXED_AT_HEAD,
        "no module under intergrax/runtime/tools imports intergrax.runtime.nexus (grep at the tip); the tier and dependency gates are green (F-0112, F-0114 runs); the independent reviewer is a record item",
        "",
        "",
        "",
        "READ",
    ),
    # -- NOT_PRODUCT
    "EDER-D-0004": (
        NOT_PRODUCT,
        "a committed inventory at an exact SHA plus a reviewer confirmation; no product code (P25: NO-CODE)",
        "",
        "",
        "",
        "P25",
    ),
    "EDER-D-0006": (
        NOT_PRODUCT,
        "a committed inventory of PARTIAL entries plus a reviewer confirmation (P25: NO-CODE)",
        "",
        "",
        "",
        "P25",
    ),
    "EDER-D-0009": (
        NOT_PRODUCT,
        "promotion of FRZ-DEBT-01..06 in the freeze checklist (T-B7-PROMOTE-DEBT) is a record step (P25: NO-CODE)",
        "",
        "",
        "",
        "P25",
    ),
    "EDER-D-0139": (
        NOT_PRODUCT,
        "retry policy is composed in intergrax/runtime/task/worker_bootstrap.py:187,:228; DocumentStoreTaskWorker hosts are the recorded exception EX-D7-02 (NOT_COMPOSED): a decision, not a defect (P25)",
        "",
        "",
        "",
        "P25",
    ),
    "EDER-D-0144": (NOT_PRODUCT, "reviewer and record item (P25: NO-CODE)", "", "", "", "P25"),
    "EDER-D-0148": (NOT_PRODUCT, "reviewer and record item (P25: NO-CODE)", "", "", "", "P25"),
    "EDER-D-0149": (NOT_PRODUCT, "reviewer and record item (P25: NO-CODE)", "", "", "", "P25"),
    "EDER-D-0150": (
        NOT_PRODUCT,
        "d8 artifact store is dormant and not composed in non-store hosts: the recorded exception EX-D8-02 (P25)",
        "",
        "",
        "",
        "P25",
    ),
    "EDER-D-0153": (
        NOT_PRODUCT,
        "documentation (BACKGROUND_TASKS.md B.2.3; PDC_GAP_REGISTER.md:171) (P25)",
        "",
        "",
        "",
        "P25",
    ),
    "EDER-D-0214": (NOT_PRODUCT, "record item (P25: NO-CODE)", "", "", "", "P25"),
    "EDER-D-0310": (NOT_PRODUCT, "record item (P25: NO-CODE)", "", "", "", "P25"),
    "EDER-D-0318": (
        NOT_PRODUCT,
        "a separate durable proof of hook_error/hook_timeout events is a test; the closure condition is a triage record",
        "",
        "",
        "",
        "READ",
    ),
    "EDER-D-0537": (
        NOT_PRODUCT,
        "run of the P6/CERT closed-world gates at an exact SHA and a known-red record; no product edit",
        "",
        "",
        "",
        "READ",
    ),
    "EDER-F-0172": (
        NOT_PRODUCT,
        "ENT-AUDIT semantic wrappers and the debt gate are tests and scripts, not under intergrax/ (P25)",
        "",
        "",
        "",
        "P25",
    ),
    "EDER-F-0173": (NOT_PRODUCT, "ticket validators and T-ENF-2 are scripts and governance (P25)", "", "", "", "P25"),
    "EDER-F-0175": (
        NOT_PRODUCT,
        "Operator decision OQ-10 first; a mapping, if chosen, adds checks under scripts/ and tests/ only",
        "",
        "",
        "",
        "READ",
    ),
    "EDER-F-0177": (NOT_PRODUCT, "wrappers and the debt gate are tests and scripts (P25)", "", "", "", "P25"),
    "EDER-N-0004": (
        NOT_PRODUCT,
        "the standalone ECAP executable is a qualification script (scripts/qualification/ecap_section_2c_gate.py exists), not under intergrax/, agents/ or applications/",
        "",
        "",
        "",
        "READ",
    ),
    "EDER-D-0646": (
        NOT_PRODUCT,
        "closure is an accepted-limitation record (owner, scope, impact class, expiry); the five surfaces are structural N/A",
        "",
        "",
        "",
        "READ",
    ),
    "EDER-D-0742": (
        NOT_PRODUCT,
        "closure is a re-run of the state_x suite with committed log and a delta audit",
        "",
        "",
        "",
        "READ",
    ),
    "EDER-D-0740": (
        NOT_PRODUCT,
        "closure is a run by a party other than the parent with committed log",
        "",
        "",
        "",
        "READ",
    ),
    "EDER-F-0140": (
        NOT_PRODUCT,
        "laboratory posture keeps its behaviour and is logged (0102b241d, #1826); closure is V6 recorded plus a cited or added gate",
        "",
        "",
        "",
        "READ",
    ),
    "EDER-F-0207": (
        NOT_PRODUCT,
        "closure traces W1-PROD-ADR and RPL-REL-SQLITE-DUCKDB evidence; its product part follows D-0163",
        "",
        "",
        "",
        "READ",
    ),
    # -- LIVE_PRODUCT
    "EDER-D-0371": (
        LIVE_PRODUCT,
        "intergrax/applications/_shared/history_continuity_composition.py:44 compose_history_continuity_authority has no production caller (grep over intergrax, agents, applications at the tip); "
        "intergrax/runtime/governance/local_history_continuity.py:348 raises when it was not composed",
        "call compose_history_continuity_authority from the host wiring of the hosts that use history continuity and add a wiring test",
        "about 2 to 4 files, under 100 lines",
        "not a freeze criterion and not required by the specification: Operator Q2 decided it scoped, no code before G2 (P26 record)",
        "READ",
    ),
    "EDER-D-0364": (
        LIVE_PRODUCT,
        "same absence as D-0371 (no production caller of compose_history_continuity_authority, intergrax/applications/_shared/history_continuity_composition.py:44); GovernedProviderInvocationDispatchGate (applications/governed_contractor_application/host/provider_invocation_lifecycle.py:146) carries no history-continuity predicate; implementation also waits for the trusted history-evidence inventory",
        "fix of D-0371 plus a predicate on the dispatch gate; blocked on the inventory input",
        "about 3 to 5 files, 100 to 200 lines",
        "not a freeze criterion and not required by the specification: Operator Q2 decided it scoped, no code before G2 (P26 record)",
        "READ",
    ),
    # -- UNDECIDED
    "EDER-D-0082": (
        UNDECIDED,
        "intergrax/platform/enterprise_audit/baseline.py has no delegation handling; delegated OD-ENT-01 promotion was moved out of intergrax/ to scripts/enterprise_audit/iiac_baseline_promotion.py (e02dc2b19, ACT-N11)",
        "if the Operator wants part (1) of Q-12 in baseline.py: accept the delegation line there (small, one module plus test)",
        "unknown until decided",
        "missing fact: the Operator ruling on Q-12 part (1) (whether baseline.py itself must accept the delegated signing form or the scripts-side validator suffices); the row closure is exactly that decision",
        "READ",
    ),
    "EDER-D-0163": (
        NOT_PRODUCT,
        "intergrax/runtime/nexus/tools/invoker.py:664,:681-702 refuses a tool invocation whose invocation_context.tenant_id differs from the run tenant (mismatch guard; a missing tenant is not refused here); "
        "tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_cross_tenant.py:48 passes at the tip; docs/project/maintainers/architecture/ADR/ADR-EBH-7-W1-PROD-DELTA-RUNTIME-TOOL-INVOKER-TENANT-GUARD.md is Accepted (retain) with a reconciliation addendum: further product change optional. "
        "The row closes on the recorded decision (Q4, recommendation A); only an Operator choice of rework or revert would make it a product change",
        "",
        "",
        "",
        "RERUN",
    ),
}
