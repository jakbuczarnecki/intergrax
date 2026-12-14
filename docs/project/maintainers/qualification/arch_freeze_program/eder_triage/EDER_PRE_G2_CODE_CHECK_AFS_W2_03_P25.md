# EDER pre-G2 code check (AFS-W2-03-P25)

Status: PROPOSAL. Base: development 2b83e2d272472927d0a3561406f773a40c9b5bc6. Specification: ARCH_FREEZE_DELIVERY_SPECIFICATION.md, AFS-W2-03.
Read-only check of 26 rows against the current tree. Nothing is accepted, closed, superseded or risk-accepted here.
Settlement table was read from PR 1978 (af-w2-03-p23, not yet on development). Row text is from register.jsonl.

## Result per row

Result key: FIXED = FIXED-ON-TREE; NO-CODE = NO-CODE-NEEDED; OPDEC = OPERATOR-DECISION.

| Id | Result | Evidence (file:line, test) |
|---|---|---|
| EDER-D-0004 | NO-CODE | Gates exist: test_rw_deps_core_ownership_declared.py, test_afs_not_composed_closed_world.py (passed). Closure = inventory, reviewer, promotion (T-B7-PROMOTE-DEBT, W7-10); FRZ-DEBT rows OPEN in PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md:295-300. Owner W3-15 is a record owner. |
| EDER-D-0005 | OPDEC | FRZ-DEBT-03 "temporary compatibility seam = 0". check_compatibility_seam_inventory.py lists 169 seams, all owner T-IGX-051-H (gate test_rw_debt03_compatibility_seam_inventory.py passed: inventory and block-new only). Q1 below. |
| EDER-D-0006 | NO-CODE | As D-0004 (FRZ-DEBT-02 = dependency-ownership gate NT-RW-DEP-01, red-first in AFS_W3_24_OP_B_RED_FIRST_SETTLEMENT_RECORD.md:36-38). Owner W3-14. |
| EDER-D-0009 | NO-CODE | As D-0004/D-0006. Closure by record and reviewer. |
| EDER-D-0125 | FIXED | Key moved out of HostDeploymentProfile (sub_profiles.py:506, extra=allow, no product field) to contracts/business_agent_deployment.py:18,27 (PR 1788, 9fbd1768d); reader _shared/business_agent_deploy_wiring.py:37. Tests: test_host_deployment_profile_business_agents_flag.py (3), pdc_x/d4/test_d4_no_product_vocabulary.py passed. The settlement "needs Operator decision W3-23 R40" and P8 cite sub_profiles.py:517 are stale; decision exists as AF-PKG2-D05. |
| EDER-D-0127 | FIXED | eval/typed_run.py:84 execute_eval_run requires EvalRunProvenance (code_sha, seed, tenant); evaluation_contracts.py:331. Test pdc_x/d5/test_d5_contracts.py:142 (r004) and :161 passed. Callers: candidate_evaluator.py:174, golden_dataset_admission.py:72. |
| EDER-D-0138 | NO-CODE | MisfirePolicy skip/fire_once/catch_up in runtime/long_running/recurrence.py:25-30,225-243; test d7/test_d7_recurrence.py:284 (R008) passed. Closure needs a recorded run. |
| EDER-D-0139 | NO-CODE | worker_bootstrap.py:187,228 accepts retry_policy; Celery path supplies it (worker_host_task_execution_composition.py:54,107); DocumentStoreTaskWorker hosts do not (EX-D7-02, NOT_COMPOSED, closed-world gate passed). BACKGROUND_TASKS.md B.2.3 states it. d7/test_d7_dead_letter.py passed. |
| EDER-D-0144 | NO-CODE | Artifact library passes (d8 tests); store not composed in research/contractor/dispute_sim hosts (EX-D8-02, NOT_COMPOSED). RuntimeContext.artifact_store unset in production, spiller inert (plan_context_invocation.py:66-72). Dormant. |
| EDER-D-0145 | FIXED | sqlite_artifact_store.py:70; d8/test_d8_versioning_and_durable_store.py:78 (survives restart) passed. Library level. |
| EDER-D-0146 | FIXED | Retention: d8/test_d8_retention.py:83 (ttl), :162 (legal hold) passed. Composed in Legal (retention_wiring.py:67, factory.py:245) and Local Workspace (artifact_retention.py:120); W3-23 statement and test_afs_w3_23_serving_classification.py cover other hosts (scoped, AF-PKG2-D03-A1). |
| EDER-D-0147 | FIXED | test_collaborative_work_exposes_no_hard_delete_api (d8/test_d8_collaborative_work_and_bundle.py:145); file passed (21 passed with D-0238 file). |
| EDER-D-0148 | NO-CODE | Governed read port governed_access.py:270 and download url :322; d8/test_d8_governed_port.py passed. Not composed in non-store hosts (EX-D8-02). |
| EDER-D-0149 | NO-CODE | Spill and context reference: d8/test_xd09_spill_and_context_reference.py:82,:148 passed; ArtifactReferenceResolver context_reference.py:143. Dormant, as D-0144. |
| EDER-D-0150 | NO-CODE | Tenant and ttl: d8/test_xd10_tenant_and_ttl.py passed. Dormant, as D-0144. |
| EDER-D-0153 | NO-CODE | Scaling boundary section exists: BACKGROUND_TASKS.md B.2.3 (PDC-D7-R021), PDC_GAP_REGISTER.md:171; W3-11 CAS record documents the plain-DocumentStore limit. Missing: non-author reviewer and link (record). |
| EDER-D-0214 | NO-CODE | memory/user_profile_legacy_wire.py is a typed historical wire reader, imported only by user_profile_serialization.py:23; not flagged by the seam gate. Row is LOW; triage record closes it. |
| EDER-D-0238 | FIXED | nexus_loop.py:790 and :1208 return AuthoritativeDecisionExposure[AgentExecutionResult] | None (2fbd21617). Test tests/unit/runtime/nexus/test_authoritative_decision_exposure_propagation.py passed. Residual object params at nexus_loop.py:1297,1318 are isinstance-narrowed; typing ratchet rows (FRZ-TYP) stay with W3-16/17. |
| EDER-D-0310 | NO-CODE | DIM16 is scoped; S2b debt is tracked in FRZ-PRD-05 (AFS_PRD05_HOOK_DURABILITY_S2B_RECORD.md). Only a shallow check; closure is a triage record. |
| EDER-D-0364 | OPDEC | compose_history_continuity_authority (_shared/history_continuity_composition.py) has no production caller. Q2 below. |
| EDER-D-0371 | OPDEC | GovernedProviderInvocationDispatchGate (governed_contractor host/provider_invocation_lifecycle.py:146-197) has no history-continuity predicate; shipped path production_external_work_composition.py:196. Q2 below. |
| EDER-F-0067 | OPDEC | verify_iiac_role_separation.py proves recorded-id consistency, not authorship; independence is process_enforced. Q3 below. |
| EDER-F-0116 | OPDEC | Reachability established below. Q4. |
| EDER-F-0172 | NO-CODE | check_architecture_debt_register.py is now a content gate (rows must start "**Closed**"; tests/qualification/ent_audit_x/acceptance/test_e03_debt_gate_content.py). Semantic wrappers skip without ENT_AUDIT_X_SEMANTIC=1, but qual_wave_lib.py:367-368 sets both vars and run_pytest_strict (:134-165) fails on any skip. Missing: A6-006 semantic run (AFS-W6-01), NPSC-4.2 record. |
| EDER-F-0173 | NO-CODE | verify_plan_approval.py and verify_ticket_lifecycle.py no longer exist (removed in cd6ee42f7, PR 1345, one global execution policy). T-ENF-2 validators over 115 tickets target removed artifacts; whether the row is then void is for the register owner. No script change reaches it. |
| EDER-F-0177 | NO-CODE | As F-0172. enterprise-audit-nightly.yml runs tests/qualification/ent_audit_x but sets no ENT_AUDIT_X_* vars; a workflow edit is governance territory, not product or script. |

Counts: FIXED 6, NO-CODE 15, OPDEC 5, CODE-NEEDED-BEFORE-G2 0, NOT DETERMINED 0. Total 26.

## F-0116 reachability (the question asked)
`engine_ref` is a string field of ContextProfile (sub_profiles.py:145) and HostContextCompositionSpec (host_profile_slices.py:76). It is used only when `engine_preset == "custom"` (application_environment_context_composition.py:63-64) and then passed to `importlib.import_module` unguarded (context_engine_resolver.py:29). No shipped profile sets it (preset helpers in _shared/context_presets.py use default/codebase/regulated_minimal/explore_child; governed_contractor package.json has engine_ref null).
- Any importable module path is imported, including Tier-2/3 modules: yes, by construction (in-process import, no prefix check). The result must be a class accepting `registry=` and a ContextEngine, so only the import side effect and a ContextEngine subclass are reachable.
- Whether untrusted input can set `engine_ref`: not established. It comes from host profile configuration. NOT DETERMINED for the trust boundary, which is why it is a question and not a code row.
- No negative test exists (COR_DRV_CLS_RECORD.md:66). Option 1 would be a product change (prefix guard plus seeded test, about 1 source file and 1 test); option 2 is an owner risk record.

## Operator questions
- Q1 (D-0005): does "temporary compatibility seam = 0" require removing the 169 inventoried shims before G2 (a large code package), or are the inventoried public compat facades classified as not "temporary"? Spec W3-15 only says inventoried and new ones blocked.
- Q2 (D-0364, D-0371): which independent anchor backend and trust domain (Decision 03, section 2), or may the contractor CREATE path stay scoped as "live qualification NOT QUALIFIED" with no code before G2? PROD-Q is closed by Operator as scoped; Decision 03 is "NOT IMPLEMENTED". Proposal: keep scoped.
- Q3 (F-0067): accept `process_enforced` independence as a permanent scoped label, or require mechanical enforcement (T-ENF-5, a scripts change that returns the campaign to W3)? Proposal: accept the label.
- Q4 (F-0116): option 1 (guard the loader, product change before G2) or option 2 (owner risk record stating who can set engine_ref)? Reserved security decision (ECS-S5-19-C01).
- D-0125 was a candidate and is not a question: the decision is already transcribed (AF-PKG2-D05) and the code matches it.
If Q1 or Q4 is answered "code", add package A (Q4: context_engine_resolver.py + test) or B (Q1: seam removals, own sizing); they are disjoint. Q3 "code" is a scripts package C.

## Implementation packages (CODE-NEEDED-BEFORE-G2)
None identified. Packages A, B, C above exist only conditionally on Operator answers.

## Not run, and limits
- Run (single files, PYTHONPATH=., main venv): pdc_x d4/d5/d7/d8 files named above; test_host_deployment_profile_business_agents_flag.py; test_rw_deps_core_ownership_declared.py, test_rw_debt03_compatibility_seam_inventory.py, test_afs_not_composed_closed_world.py; test_authoritative_decision_exposure_propagation.py; tests/unit/qualification/test_ec_register_triage.py. All passed.
- The brief named tests/unit/docs/test_ec_register_triage.py; that path does not exist. The file is tests/unit/qualification/test_ec_register_triage.py and was run instead.
- Not run: ebh_6 q2d2 dual-path test, ENT-AUDIT semantic matrix (needs ENT_AUDIT_X_* env), typing ratchet tests, any F-0116 loader test (none exists), nightly workflow.
- D-0310 and D-0214 were checked shallowly; D-0153, F-0172, F-0173, F-0177 closure still needs records the code cannot supply.
- No goal test-claim was opened for this item.
