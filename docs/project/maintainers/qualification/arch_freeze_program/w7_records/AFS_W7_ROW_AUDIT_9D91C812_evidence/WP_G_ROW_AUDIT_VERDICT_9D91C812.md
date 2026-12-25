# WP-G row audit verdicts at the M3 candidate 9d91c8120c (families SEC and TEN)

## 1. Header

- Package WP-G. Families: SEC (10 rows), TEN (12 rows). Owning W7 tasks: AFS-W7-19 (SEC), AFS-W7-06 (TEN). Item: AFS-W7-05-P77. Date: 2026-12-24.
- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
- Audited SHA (NEW): `9d91c8120c83b6de36e1d7f164f78e351ee97002`. OLD: `026479a835588a281517cf302e390e6770b725bc`.
- Documents read at `a804d6593af265adb1da876f7bfa9343d6b3f91d` (differs from NEW under `docs/` only). The debt register, the W7-17 residual record and OD-AF-56 were read at `development` `712be459b636e6835265dfb7fbcab2c24b24e34b`.
- Run-index branch `afs-w7-05-p70-run-index`: record at `615b183e3e6e38301360b9298b8d30933e30b22c`, addendum at `2767e7304731afb86bbdded982fa1ef046fc3fde`. Non-run evidence branch `afs-w7-05-p71-nonrun-evidence` at `5eb703010a6962aecfd39922f7a37d9c232d8937`.
- M3 is not pinned to NEW at the time of this audit. These verdicts are prepared for a pin at exactly NEW; they become the W7 row verdicts only if M3 is pinned to exactly that SHA.
- I wrote none of the code, tests, documents or evidence audited here.
- This file changes no row status.

## 2. Counts

| rows | PASS | FAIL | NOT DETERMINABLE | outside W7 | recorded exclusions |
| --- | --- | --- | --- | --- | --- |
| 22 | 16 | 0 | 6 | 0 | 5 rows carry an excluded part: SEC-01, SEC-04, SEC-09 (X-1); SEC-05, SEC-06 (X-2) |

NOT DETERMINABLE: `FRZ-SEC-01`, `FRZ-SEC-04`, `FRZ-SEC-05`, `FRZ-SEC-06`, `FRZ-SEC-09`, `FRZ-TEN-04`. All are class E. None rests on a red node or on a code path found to break the criterion.

## 3. Verdicts

Run names: `tenant_x` = CI `pt_b01` run 51549532238, `tenant_x.xml` (238 passed); `pt_v03`/`pt_b02` = CI runs 51553964131 and 51553403412; `pdcx_*`, `toolprov_1`, `toolloop`, `rt`, `prod_q_*`, `g_apps`, `t_ten10_*`, `harness_01_0` = local runs of the run index; `own` = the run of section 8 (`WP_G_targeted.xml`, 232 passed). Every node named below passed and was not skipped in the named run.

Runs that ended on a modified tree (run index section 4; specification 1.8a rule 2): of those, this file relies on `toolloop` (SEC-03) and `t_ten10_mcp` (TEN-10). The relied test files do not reference `platform_proofs/scenarios/ai_incident_investigation/`, so their inputs do not include the five rewritten files; the results are carried over on that basis. `tenant_x` is taken from CI, not from the local `tenant_x_0`. `prod_q_1` (SEC-04, same basis) does not change a verdict.

Product delta: `git diff ac333eac..NEW -- intergrax applications agents` is empty, and `tenant_x::test_tenant_x_delta_scoped_gate::test_real_delta_is_fully_classified` passed. That is a path classification; the behaviour of the W7 repairs is judged by the nodes below.

| FRZ_ID | verdict | evidence at NEW (node names with run name, file:line) | delta reading | gap class and closing action |
| --- | --- | --- | --- | --- |
| FRZ-SEC-01 | NOT DETERMINABLE | `own`: `test_runs_tenant_binding` (26 cases: `..only_the_owner_tenant_reads_or_cancels_a_run`, `..task_naming_another_identity_is_refused_before_a_run_exists`, `..a_store_that_records_no_owner_answers_nobody`); `test_caller_metadata_ingress_refusal` (50); `test_ebh_4_b4_tenant_isolation` (50). `tenant_x` adversarial nodes. Code: `intergrax/fastapi_core/runs/router.py:21`, `:85`; `runtime/task/task_run_bridge.py:58`. | The `/runs` contradiction that reopened the row (repair `22b82d37a6`) is closed by the nodes above; run ids are server-generated (`uuid4`). The W7 repair `163e2082c8` also changed `intergrax/runtime/workspace/manager.py`, `runtime/nexus/orchestration/workspace_cleanup.py` and `run_artifact_bundle_builder.py` (shadow workspaces); no node for that behaviour is named in any JUnit at NEW. | E: run with `--junitxml` at NEW `tests/unit/runtime/workspace/test_afs_w7_10_shadow_manager_key.py`, `tests/unit/runtime/nexus/orchestration/test_afs_w7_10_orchestration_shadow_tenant.py`, `.../test_afs_w7_10_orchestration_sandbox_tenant.py`, `tests/unit/runtime/sandbox/test_afs_w7_10_session_manager_key.py`. Live part: recorded exclusion X-1. |
| FRZ-SEC-02 | PASS | `test_d6_secrets` (`pdcx_1`), `test_d6_signing_fail_closed` (`pdcx_3`), `test_xd06_credential_revocation` (`pdcx_0`), `test_d6_demo_seed_gate` (`pdcx_3`). | The relied test files are unchanged; no changed product path with a secret, credential or signing name in OLD..NEW. | none |
| FRZ-SEC-03 | PASS | `test_d6_secrets::test_d6_r007_gate_rejects_synthetic_raw_secrets` (`pdcx_1`); `test_platform_secret_tools_boundary` (`toolprov_1`); `test_tool_loop_integration::test_put_secret_value_reaches_store_but_not_traces_through_tool_loop` (`toolloop`). Limits of OD-AF-42 kept. | As SEC-02. | none |
| FRZ-SEC-04 | NOT DETERMINABLE | `test_fc3_inbound_verifier_fail_closed` and `test_hook_runtime_guard_error_timeout_durable` (`rt`); `test_afs_prd05_s2b_..` (`prod_q_0`), `test_afs_prd05_ig_f01_..` (`prod_q_1`); `own`: `test_tenant_residuals_fail_closed::..strict_run_route_refuses_unauthenticated_tenant`; `g_apps`: `test_serving_defaults_tenant_fail_closed`. The residual entries `EDER-D-0364` and `EDER-D-0344` read `EXCEPTION_ACCEPTED` in the register, so the publication gap of the previous round is closed. | Ingress repairs (`db0e0139f4`..`a0c0f4f2a9`) are covered by `own` `test_caller_metadata_ingress_refusal`. | E: the cell's node `tests/unit/architecture/test_rw_gates_production_only_bypass.py::test_nt_prd_08_2_pis_only_create_fails_provenance_inventory` is in no JUnit at NEW (gate-marked, inside `ci full` 51553389970 which uploads none); run that file with `--junitxml` at NEW. Live part: X-1. |
| FRZ-SEC-05 | NOT DETERMINABLE | `own`: `test_p0_safety_7_sandbox_isolation_fail_closed` (15). `x_integration_runtime`: the 11 reference-substrate physical egress cases are **skipped** ("requires Linux/WSL2"). | Sandbox repairs `7e32996249` and lab sandbox tenant: `own` `test_afs_w7_05_sandbox_tenant_case_scope`, `test_afs_w7_10_lab_sandbox_tenant`, `test_afs_w7_10_sandbox_run_tenant`. | E: the AW-7C PHYSQ replay required by checklist line 81 (authorised by OD-AF-41 ruling 7) has no run at NEW: run `tests/integration/runtime/sandbox/reference_substrate/test_reference_physical_egress_qualification.py` as root on a qualified Linux environment. The logical egress deny-all file `test_network_egress_contract.py` has no named case either and belongs in the same run. Provider part: X-2 (OD-AF-18). |
| FRZ-SEC-06 | NOT DETERMINABLE | `test_d1_adversarial_lifecycle::test_r003_*`, `::test_r013_*` (`pdcx_1`); `test_d1_repair_revocation_recheck` (`pdcx_4`); `test_d6_plugin_provenance::test_d6_r016_*` (`pdcx_4`); `test_d6_amendment1_gap_closures::test_d6_r016_require_provenance_without_policy_fails_closed` (`pdcx_1`); `own`: `test_package_attestation_verification` (18). Code: `runtime/security/defense_plugin_loader.py:79`, `applications/_shared/environment_wiring.py:353`. | No relied test file changed. The mechanism and the lifecycle are proven; that strict and product roots actually demand provenance ("plugin trust model stays mandatory") has no named node at NEW. | E: run with `--junitxml` at NEW `tests/unit/runtime/security/test_rw_supply_defense_plugin_provenance_required.py` and `.../test_supply_catalog_entry_point_provenance.py` (no `gate` marker: they are in no run at NEW at all). Provider part: X-2. |
| FRZ-SEC-07 | PASS | Document row: `SECURITY_ARCHITECTURE.md:39-43` (limitations L1-L5) and section 3 (scoped reference substrate, with its anchor); `SECURITY_ARCHITECTURE_D1_D8.md` section 6. | The D1-D8 satellite changed by two added lines in OLD..NEW; the limitation list is unaffected. The claim is bounded; it does not claim the substrate replay at NEW (see SEC-05). | none |
| FRZ-SEC-08 | PASS | `test_d6_poisoning_default` (`pdcx_0`), `test_d2_context_fidelity` (`pdcx_2`), `test_xd06_provider_boundary` (`pdcx_2`), `test_d6_tool_input_defense_path` (`pdcx_4`), `test_d8_governed_port` (`pdcx_3`), `test_harness_01_w3_r1_typed_contract_gates` (`pt_v03`, `pt_b02`, `harness_01_0`). | `52590f4fe3` (typed retrieval trust seam, `context_builder.py`, `uaep_assemble.py`) is covered by the harness_01 gates. PDC-D8-R010 is outside the frozen scope (OD-AF-38 ruling 6). | none |
| FRZ-SEC-09 | NOT DETERMINABLE | `test_d8_retention` (`pdcx_4`), `test_d2_memory_retention` (`pdcx_3`). Code statements of the OD-AF-47 ruling 2 limitation repeated at NEW: artifact retention is composed only under `applications/legal_application` and `applications/local_workspace_application`; `register_memory_retention_sweep_task` (`intergrax/memory/retention_sweep.py:339`) has no caller. | No relied test file changed. | E: the guard of the accepted limitation, `tests/unit/architecture/test_afs_w3_23_serving_classification.py::test_no_strict_production_host_composes_an_artifact_store_without_retention`, is in no JUnit at NEW (gate-marked, `ci full` only); run that file with `--junitxml` at NEW. Live part: X-1. |
| FRZ-SEC-10 | PASS | Document row: `SECURITY_ARCHITECTURE_D1_D8.md:64` section 5 matrix: the platform enforces policy gates and does not implement storage encryption, key custody or residency; owners named per concern. | Two added lines in the satellite; the matrix content holds. | none |
| FRZ-TEN-01 | PASS | `tenant_x`: `tx_r1_q09_adversarial_root_admission_missing_tenant`, `tx_r1_q10_..functional_evidence_missing_tenant`; `own`: `b4_a_direct_task_empty_tenant_rejected`, `b4_bridge_missing_tenant_rejected`, `bridge_refuses_a_task_naming_another_identity`. | Repairs derive identity from the typed request (`a0c0f4f2a9`); covered by the bridge and ingress nodes. | none |
| FRZ-TEN-02 | PASS | `tenant_x`: `tx_r2_q03_e2e_chain_transitions_present`, `tx_r4_q07_adversarial_background_identity`, `tx_r4_q08_adversarial_vendor_async_queue`; `own`: `b4_task_envelope_round_trip_tenant`, `b4_runtime_request_from_envelope_tenant_chain`; `trace_x` (CI `pt_b01`). | Queue ledger claim repair `5508b7b932` concerns owner equality, not tenant propagation. | none |
| FRZ-TEN-03 | PASS | `tenant_x`: `tx_final_r1_q12_f9_dedicated_replace_drop_widen`, `tx_r1_q08`, `tx_r1_q12`; `own`: `test_caller_metadata_ingress_refusal::..host_owned_key_is_refused`, `b4_delegation_actor_tenant_preserved`, `b4_r3_acp_shim_request_vs_step_mismatch_rejected`. | Ingress repairs covered by `own`. | none |
| FRZ-TEN-04 | NOT DETERMINABLE | `tenant_x`: `tx_r2_q07_adversarial_vector_scope_cross_tenant`, `tx_r3_q07_adversarial_durable_load_cross_tenant`; `own`: `test_runs_tenant_binding`, `test_afs_w7_05_receipt_tenant_scope` (6), `test_afs_w7_05_sandbox_tenant_case_scope` (5), `test_afs_w7_10_lab_run_tenant` (13), `test_afs_w7_10_lab_sandbox_tenant` (10). | `/runs`, delivery ledger, sandbox reattach and lab sandbox repairs are covered. The shadow-workspace paths changed by `163e2082c8` have no named node at NEW. | E: the same four files as `FRZ-SEC-01`, run once with `--junitxml` at NEW, close both rows. |
| FRZ-TEN-05 | PASS | `tenant_x`: `tx_r2_q05_adversarial_cross_tenant_credential_broker`, `tx_r2_q02_canonical_mechanism_inventory_bounded`, `tx_final_q05_composed_adversarial_negatives_executable`; `own`: `test_afs_w7_10_lab_sandbox_tenant`. | Lab host wiring change covered by the lab nodes. | none |
| FRZ-TEN-06 | PASS | `tenant_x`: `tx_r2_q05`, `tx_r2_q06_adversarial_missing_tenant_credential_scope`; `toolprov_1`: `test_platform_secret_tools_boundary`. | No change in OLD..NEW on the credential paths by name. | none |
| FRZ-TEN-07 | PASS | `tenant_x`: `tx_r1_q10`, `tx_r2_q08_adversarial_reference_executor_evidence_tenant`, `tx_r4_q09_adversarial_functional_evidence_tenant`; `own`: `test_afs_w7_05_receipt_tenant_scope`, `b4_c_task_completed_tenant_a_reads_trace_for_a_only`. | Delivery ledger read repair `1061459aa1` covered by `own`. | none |
| FRZ-TEN-08 | PASS | `tenant_x`: `tx_r3_q05_adversarial_checkpoint_recovery_cross_tenant`, `q06`, `q07`, `q08`, `q09_retry_resume_preserves_tenant`; `own`: `test_afs_w7_05_pause_continuation_scope` (7). | Continuation id repair `8f22371805` covered by `own`. | none |
| FRZ-TEN-09 | PASS | `tenant_x`: `tx_r1_q06_cross_tenant_inventory_derived_not_empty_tuple_constant`, `tx_r1_q07_silent_substitution_mechanical_discovery_runs`, `tx_final_q05`; `own`: `authenticated_tenant_caller_is_refused`. | No W7 change adds a cross-tenant route among the files read. The nodes prove denial and no implicit bypass; see section 9. | none |
| FRZ-TEN-10 | PASS | `g_apps`: `test_serving_defaults_tenant_fail_closed`; `t_ten10_mcp`: `test_rw_tenant_mcp_client_asserted_tenant` (5); `t_ten10_detector`: `test_nt_ten_10_3_default_tenant_detector` (4); `own`: `test_tenant_residuals_fail_closed` (21); `tenant_x`: `tx_r3_q06_adversarial_missing_tenant_no_global_recovery`. | The three named NT-TEN-10 nodes now exist by name at NEW: the gap of the previous round is closed. | none |
| FRZ-TEN-11 | PASS | `tenant_x`: `tx_r1_q04_authority_resolutions_carry_typed_evidence`, `tx_p0_r3_q02_validator_fixture_not_mint_authority`, `tx_p0_r3_head_q01_validators_not_counted_as_mint_rewrite`; `own`: `b4_r1_codecraft_ownership_caller_mismatch_rejected`; `t_ten10_mcp`: client-asserted tenant refused. | Ingress and lab gate repairs narrow what a caller can supply. | none |
| FRZ-TEN-12 | PASS | `tenant_x` (238 passed: `tx_final_r1_q14_current_head_executes_ten_classes`, `tx_final_r1_q15`, `tx_final_r1_q18_frz_ten_12_fails_when_any_f_fails`, R2 provider, R3 recovery, R4 evidence adversarials). | The row asks that executable adversarial tests prove isolation on the critical paths; they exist and passed. The unnamed shadow nodes are charged to TEN-04, not here. | none |

## 4. FAIL rows

None.

## 5. Operator questions (class O)

None met. The 22 reds without a known-red row (AFS-W7-05-P86) are not relied on by any row of this package.

## 6. Document edits owed (class D-IN) and unsupported claims

A producer applies these; none changes a verdict above.

1. Checklist `FRZ-SEC-04` (line 228) cites "CI full run 50854742120" and the `026479a8` local run; neither is evidence at NEW.
2. Checklist `FRZ-SEC-09` (line 233): "AFS-W7-05 state at `112a1eb9` (M3^5 candidate evidence, not final M3 evidence..." and "The code statements behind the limitation are observed at 026479a8, to be repeated at the new M3". Add: "Repeated at `9d91c812`: artifact retention is composed only by the Legal and Local Workspace hosts; `register_memory_retention_sweep_task` has no caller."
3. Checklist `FRZ-SEC-02` and `FRZ-SEC-08` cells cite node results at `026479a8`; re-cite the runs of this file when M3 is pinned.
4. Checklist `FRZ-SEC-03` cell opens with "No evidence cited", superseded by the later text of the same cell.
5. Matrix line 116 and line 451 (`FRZ-SEC-01`): "awaiting confirmation at the new M3". The `/runs` confirmation is in section 3; the row stays undetermined for the shadow-workspace nodes.
6. Checklist TEN cells state "FRZ-TEN reconciliation = 12/12" and "production delta = 0" bound to `5ccb72fccd4e3820ebdc9c18008afe6f7d59f558`; this is history, not a statement at NEW. The `FRZ-TEN-10` cell's "4 passed" / "5 passed" results are of the previous candidate.
7. `PDC_DOMAIN_REQUIREMENTS_MATRIX.md` line 145 (PDC-D6-R023) reads `ABSENT` although `SECURITY_ARCHITECTURE_D1_D8.md` section 5 is that matrix; line 138 (PDC-D6-R016) reads `PARTIAL` although its `test_d6_r016_*` nodes pass. Both are snapshot labels.

## 7. Family requirements

AFS-W7-06 needs 12 of 12 TEN rows (closure condition N4): **not met**. 11 of 12 PASS; `FRZ-TEN-04` is NOT DETERMINABLE. One run of the four files named there would give the missing evidence.

AFS-W7-19 (SEC): 5 of 10 PASS. The missing evidence is one targeted run of 8 test files (rows SEC-01, 04, 06, 09) and the Linux substrate replay (SEC-05).

## 8. Own runs

One run, my own verification run, one pytest process, 12 files (the package cap, all used; the files named as closing actions were identified after it):

```
uv run --extra dev-ci --extra dev-unit-cert pytest tests/unit/api/fastapi_core/runs/test_runs_tenant_binding.py tests/unit/applications/test_caller_metadata_ingress_refusal.py tests/unit/applications/test_afs_w7_10_lab_run_tenant.py tests/unit/applications/test_afs_w7_10_lab_sandbox_tenant.py tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py tests/unit/runtime/human/test_afs_w7_05_pause_continuation_scope.py tests/unit/runtime/sandbox/test_afs_w7_05_sandbox_tenant_case_scope.py tests/unit/debug/test_afs_w7_05_receipt_tenant_scope.py tests/unit/applications/test_tenant_residuals_fail_closed.py tests/unit/runtime/security/test_p0_safety_7_sandbox_isolation_fail_closed.py tests/unit/agent_distribution/test_package_attestation_verification.py tests/unit/runtime/qualification/test_ebh_4_b4_tenant_isolation.py -q -rs -p no:randomly --basetemp=.tmp/pt/g1 --junitxml=.tmp/w7rows/WP_G_targeted.xml
```

Exit 0; `232 passed, 7 warnings in 53.03s`; tree clean afterwards. Worktree at `a804d6593a` (docs-only difference from NEW). JUnit sha256 as produced `4581fdff15cfaee173badb4ac5282a6b473a1dcaa071bef7ae87a4600ba672d2`; published copy `WP_G_targeted.xml` (hostname redacted) sha256 `6a541b4fe18c1ffa618056d30aca38bcc10a0d5fd25f9f38e4e6bd0790f31784`.

## 9. Not checked

- Live provider, identity provider and multi-instance behaviour (X-1); production sandbox providers (X-2).
- Whether any legal cross-tenant action is admitted somewhere with a typed contract, authority, policy and audit (`FRZ-TEN-09`): I verified the denial side only.
- The `tenant_x` mechanism inventories were not re-derived; their classifications are taken from the passing gates.
- The legal host composition test of `/runs` (`applications/legal_application/tests/host/test_legal_runs_tenant_binding.py`) is in no run at NEW; no verdict relies on it, the shared router nodes are relied on instead.
- Every strict composition root individually for `FRZ-SEC-06` and `FRZ-SEC-04`; only the shared wiring lines cited were read.
- Previous-round verdicts were used as context only.

## Leg 2 (2026-12-24): rows re-rated on the addendum 2 runs

Item AFS-W7-05-P93. Evidence: branch `afs-w7-05-p87-class-e-runs` at `05df2017122cacf8b35ad1418960d745bddbc27a`, `AFS_W7_05_9D91C812_RUN_INDEX_ADDENDUM_2.md`, `p87_b_unit_runtime.xml` (260 passed, 0 skipped) and `p87_d_unit_architecture.xml` (29 passed, 0 skipped). Only the five rows below are re-rated; every other leg 1 verdict stands.

What I checked: every node named below is in the JUnit by name and passed; the test files and, for SEC-06, the loader code were read at `9d91c8120c`; the digests of the original JUnit files match addendum section 8 and the digests of the committed copies match `SHA256SUMS.txt`. That the tree under test was the candidate, clean and with nothing deselected, is the statement of addendum sections 1 and 3; the JUnit files carry no SHA. I ran no test in this leg.

Limit of the evidence for every row below: one local Windows run per file; no Linux run, no CI run, no repetition. The relied behaviour is in-process Python (keys, tenant comparison, admission refusal, AST gates), so I accept one run for it. It says nothing about live behaviour (X-1).

| FRZ_ID | leg 1 | leg 2 | evidence file and node | reason |
| --- | --- | --- | --- | --- |
| FRZ-SEC-01 | NOT DETERMINABLE (E) | PASS | `p87_b`: `test_afs_w7_10_shadow_manager_key` (3, `..pairs_that_join_to_the_same_text_get_separate_workspaces`); `..orchestration_shadow_tenant` (4, `..rollup_does_not_list_a_workspace_of_another_tenant`, `..cleanup_does_not_delete_a_workspace_of_another_tenant`); `..orchestration_sandbox_tenant` (5, `..missing_run_tenant_neither_lists_nor_deletes`); `..session_manager_key` (3). | The missing shadow-workspace behaviour of `163e2082c8` (tuple key, refusal in rollup and cleanup) is asserted with a foreign tenant and with the owner tenant as control. The only product callers of `shadow_manager.get` are the two guarded ones. With the leg 1 evidence the in-repo part holds. Live part: X-1. |
| FRZ-TEN-04 | NOT DETERMINABLE (E) | PASS | The same four files. | Cross-tenant workspace and session access by id or by a colliding joined key is blocked; the leg 1 gap is closed. |
| FRZ-SEC-04 | NOT DETERMINABLE (E) | PASS | `p87_d`: `test_rw_gates_production_only_bypass::test_nt_prd_08_2_pis_only_create_fails_provenance_inventory`; in the same file `..nt_prd_08_1_no_production_only_control_bypass` and its four seeded controls. | The node asserts exit 1 and the exact list of unproven CREATE invocation ids. It was the only missing node. The row text keeps its own bounds: the inventory is not history compatibility evidence. Live part: X-1. |
| FRZ-SEC-09 | NOT DETERMINABLE (E) | PASS | `p87_d`: `test_afs_w3_23_serving_classification::test_no_strict_production_host_composes_an_artifact_store_without_retention`, the seeded controls `..seeded_host_with_store_and_no_retention_fails_the_gate[*]` (3) and `..only_legal_and_local_workspace_compose_artifact_retention`. Statements at NEW: `SECURITY_ARCHITECTURE_D1_D8.md:77` (retention and deletion by role), `OBSERVABILITY.md:759` and `:1309` (redaction), `AFS_W3_23_SERVING_AND_RETENTION_CLASSIFICATION.md` (hosts without an artifact store). | The guard of the accepted limitation (OD-AF-47 ruling 2) passes and its negative controls show it can fail. Bounds: the gate scans host directories only, not stores opened by shared wiring; no single per-data-class table for redaction exists; D-04 and the `ARTIFACT_LIFECYCLE.md` declared exceptions stay open. The row asks for explicit responsibility, not composed retention. Live part: X-1. |
| FRZ-SEC-06 | NOT DETERMINABLE (E) | NOT DETERMINABLE (E) | `p87_b`: `test_rw_supply_defense_plugin_provenance_required` (4: strict and product roots refuse an unattested defense plugin; non-strict control loads); `test_supply_catalog_entry_point_provenance` (4: integration and context plugins refused before import on a STRICT root). | The leg 1 closing action is done and proves three groups (security defenses, integrations, context). It does not show the row's "no untrusted activation" for the other entry-point groups. `OD-PDC-SCOPE-07` (ADR-PDC-06) says unsigned plugins are rejected in strict profiles. A code search at NEW, new in this leg, finds no provenance or attestation check in the loader files of policy rules and definitions (qualification admission for rules is a different check), decision plugins, memory stores, RAG chunkers, retrievers and rerankers, execution authority and budget policies, tool selection, invocation patterns and vendor knowledge. Discovery is off unless switched on. I did not reproduce a strict root activating such a plugin, so this is not a FAIL. |

Closing action for `FRZ-SEC-06`: for each entry-point group above, either a node at NEW showing that a strict and a product root refuse an unattested entry point before import, or a recorded statement, on an existing Operator decision, that the group is outside the plugin trust model. A group a strict root does load unattested is a product defect to repair, not an evidence gap. Provider part: X-2.

Package counts after leg 2: 22 rows, 20 PASS, 0 FAIL, 2 NOT DETERMINABLE (`FRZ-SEC-05`, Linux replay not run; `FRZ-SEC-06`). TEN 12 of 12 PASS (the AFS-W7-06 N4 count is met for a pin at exactly NEW); SEC 8 of 10 PASS. This section supersedes the section 2 counts and the section 7 figures; it changes no row status.
