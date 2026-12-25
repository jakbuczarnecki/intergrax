# AFS-W7-05-P81: independent row audit WP-K (OBS, REG) at `9d91c8120c`

## 1. Header

- Package WP-K; families OBS (7 rows, owning task AFS-W7-12) and REG (10 rows, owning task AFS-W7-16). Item AFS-W7-05-P81.
- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
- Audited SHA: `9d91c8120c83b6de36e1d7f164f78e351ee97002` (NEW). Previous M3 (OLD): `026479a835588a281517cf302e390e6770b725bc`.
- Documents read at HEAD `a804d6593af265adb1da876f7bfa9343d6b3f91d` (differs from NEW under `docs/` only).
- Run index: branch `afs-w7-05-p70-run-index` at `2767e7304731afb86bbdded982fa1ef046fc3fde`. Non-run evidence: branch `afs-w7-05-p71-nonrun-evidence` at `5eb703010a6962aecfd39922f7a37d9c232d8937`.
- M3 is not pinned to NEW when you audit. Your verdicts are prepared for a pin at exactly NEW. They become the W7 row verdicts only if M3 is pinned to exactly that SHA.
- Independence: I wrote none of the code, tests, documents or evidence audited here.
- This file changes no row status.

Paths: `AF/` = `docs/project/maintainers/qualification/arch_freeze_program/`; `Q/` = `docs/project/maintainers/qualification/`.

Run names used below: local runs of the run index (`qual_x_0`, `qual_x_1`, `qual_x_2`, `dima_nodes`, `x_conformance_runtime`, `compatx_*`, `config_x_*`, `state_x_*`, `tenant_x_0`, `roadmap_replay_x_0`); CI runs at NEW `pt_b01` 51549532238, `pt_b02` 51553403412, `pt_v03` 51553964131, `ci full` 51553389970 attempt 2; own runs `WP_K_obs` and `WP_K_reg` (section 8).

Tree rule (specification 1.8a, rule 2): `qual_x_0`, `qual_x_2`, `config_x_1`, `compatx_1`, `compatx_3` and `tenant_x_0` ended on a modified tree. The five modified files under the ai_incident_investigation `output/` directory are named only by that scenario's code, by the indirect_prompt_injection `run_proof.py` and by `test_canonical_reproduction.py`; no `tests/qualification/qual_x` file reads them. The `qual_x` results are taken as carried over on that basis. The REG-05 counters rest on the separate runs of the non-run evidence record, not on the lane runs.

## 2. Counts

| rows | PASS | FAIL | NOT DETERMINABLE | outside W7 | recorded exclusions |
|---|---|---|---|---|---|
| 17 | 11 | 1 | 5 | 0 | 1 |

- PASS: OBS-01, 02, 03, 05, 06, 07; REG-01, 02, 03, 08, 10.
- FAIL: REG-06.
- NOT DETERMINABLE: OBS-04 (E), REG-04 (O), REG-05 (O), REG-07 (E), REG-09 (O).
- Recorded exclusion: FRZ-REG-08 live sub-row B (X-1, OD-AF-27); no verdict on it.

## 3. Rows

| FRZ_ID | verdict | evidence at NEW (node names with run name, file:line) | delta reading | gap class and closing action |
|---|---|---|---|---|
| FRZ-OBS-01 | PASS | `WP_K_obs`: `test_initialized_scenario_runtime_spine_proof[*]` (4, `tests/integration/scenarios/test_obs_universal_spine_scenarios_e2e.py:51`), `test_publication_spine_budget_within_target` (`tests/unit/runtime/events/test_spine_consolidation.py:43`), `test_g5_otlp_event_export_sink_passes_payload_to_transport` (`tests/unit/runtime/architecture/test_harness_w5_typed_observability_transport_gate.py:176`). Code `intergrax/runtime/events/event_bus.py:125`. | Mapped: observer script `scripts/observer/obs_lifecycle.py` and tests; not the platform spine. `runtime_event_metric_scope.py` changes an exception type for a concurrent scope; not a spine property. | none |
| FRZ-OBS-02 | PASS | `WP_K_obs`: `test_exporter_failure_does_not_remove_canonical_event` (`tests/unit/runtime/observability/test_harden_3c_export_failure_semantics.py:131`, file 11 of 11), `test_diagnostic_persistence_does_not_mutate_execution_reconstruction` (`tests/integration/runtime/test_obs_diag_conformance_e2e.py:295`). `pt_b01`: `test_txp0_q09_*`, `test_txp0_q24_no_alternate_execution_truth_in_observability`. | No mapped product change touches the property. | none |
| FRZ-OBS-03 | PASS | `WP_K_obs`: `test_ue_11f_diagnostics_has_no_execution_lifecycle_ownership` (`tests/unit/runtime/diagnostics/test_ue_11f_observability_diagnostic_correlation.py:599`), `test_reconstruction_input_immutable_through_diagnostic_spine` (conformance `:308`). `pt_b01`: `test_txp0_q08_*`, `test_txp6_q05_diagnostics_terminal_authority_zero` (`tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py:87`). | No mapped product change touches the property. | none |
| FRZ-OBS-04 | NOT DETERMINABLE | Confirmed part: `pt_b01` `test_txp1_q01_*`, `test_txp1_q19_*`; `WP_K_obs` `test_child_lineage_comes_from_shared_reconstruction` (conformance `:164`), `test_emit_domain_signal_propagates_trace_context` (`tests/unit/runtime/events/test_w3c_trace_context.py:76`), `test_ue_11f_real_terminal_failure_correlates_execution_identity_through_obs_evidence` (`:470`). | `intergrax/runtime/attestation/boundary_emitter.py:89`: the boundary event `task_id` now comes from `state.request.task_id` (before: metadata `task_id`, else session id). The change is mapped to GOV/SEC/TEN, not OBS; it changes a correlation ID on an evidence record, so it touches this row. No node asserts that value: `tests/unit/runtime/attestation/test_boundary_emitter.py` (`:163`, passed in `WP_K_obs`) contains no `task_id` check, and the delta record `tests/qualification/roadmap_replay_x/_afs_w7_05_closure_prod_delta.py` says so. Reading the code shows the typed ID; reading is not a node. | E: run at NEW one node that emits through `ExecutionBoundaryEmitter` with a metadata `task_id` different from `request.task_id` and asserts `event.task_id == str(request.task_id)`. |
| FRZ-OBS-05 | PASS | `pt_b01`: `test_txp6_q03`, `q04`, `q07`, `q13`, `q14`, `q15` (`test_trace_x_p6_closed_world_gates.py:68-206`). `WP_K_obs`: `test_indirect_prompt_injection_execute_scenario_task_persists_terminal_events` (spine `:86`), `test_terminal_failure_creates_problem_and_read_model` (conformance `:107`). | `execution_terminal/persistence.py:155-158` turns a `ValueError` for a corrupt stored `run_id` into `ExecutionTerminalError`; the read failed before and fails now, so no terminal state is observed differently. No node asserts this branch (noted, not rated as a gap for this row). | none |
| FRZ-OBS-06 | PASS | `pt_b01`: `tests/qualification/trace_x/test_trace_x_p3_tool_provider_effect_attribution.py` (36 passed, incl. `test_txp3_adversarial_t1_tool_reconstructs_exact_execution`), `test_txp0_q15_*`. `WP_K_obs`: `test_initialized_scenario_runtime_spine_proof[*]`. | `nexus/tools/invoker.py` adds `run_tenant_id` to the tool request; no side-effect path is added or removed. The exact-attribution blockers listed in `_trace_x_p3_support.py:240-266` belong to FRZ-TRC-04 and FRZ-TRC-06, not to this criterion. | none |
| FRZ-OBS-07 | PASS | `WP_K_obs`: conformance file 11 of 11; `tests/unit/debug/test_afs_w7_05_receipt_tenant_scope.py` 6 of 6. `pt_b01`: TRACE-X P2 file incl. `test_txp2_q03_*`. Code `runtime/observability/reconstruction/execution_reconstruction.py:100`. | `intergrax/debug/router.py` refuses delivery receipts and dead letters to tenant callers (covered by the receipt file). | none |
| FRZ-REG-01 | PASS | `qual_x_1`: `test_qual_x_population_e_rollup.py` 7 of 7 (`:39-84`), `test_qual_x_final_invariant_coverage_catalog_integrity.py` 8 of 8. All 64 nodes named by the rollup (14 required rows): 60 passed by name in runs at NEW; 4 (`test_multi_agent_coordination_collaborative_authority.py` 2, `test_gr3_canonical_inner_enforcement.py` 1, `test_harness_w4_r1_production_tool_admission_behavior.py` 1) are `gate`-marked `tests/unit` nodes covered by the successful shards of `ci full`, which publishes no per-node result. Scope: OD-AF-41 ruling 1. | Mapped changes alter no rollup mapping result: the rollup ran at NEW. | none |
| FRZ-REG-02 | PASS | Rollup as in REG-01; P2 catalog nodes (26: 22 by name, 4 the same `ci full` nodes), `dima_nodes` and `qual_x_0` P2 file 6 of 6; P3 catalog nodes 10 of 10 by name, `qual_x_1` P3 file 21 of 21. Scope: OD-AF-41 ruling 1. | As REG-01. | none |
| FRZ-REG-03 | PASS | `qual_x_1`: rollup `test_population_e_negative_control_*`, `test_qual_x_p3_synthetic_stale_hardening_allowlist_entry_would_fail`; `dima_nodes`: P2 negative ingress nodes; `pt_b02`/`pt_v03`: `test_harness_01_unknown_importer_is_unclassified_not_legal`, `test_harness_01_synthetic_d5_unauthorized_callsite_would_fail_allowlist`. | As REG-01. | none |
| FRZ-REG-04 | NOT DETERMINABLE | `qual_x_2`: `test_qual_x_reg04_allowlist_minimality.py` 6 of 6 (`:43-71`). It covers the five allowlists of `_reg04_allowlist_inventory.py:153` (F11 gate families). Other allowlists exist outside that inventory (for example `tests/unit/runtime/architecture/gr2_r3_model_c1_gate_policy.py:19-71`, `scripts/maintenance/check_dependency_ownership.py:20`, `scripts/maintenance/check_static_secret_literals.py:67`); I did not judge them. | Covered allowlists pass at NEW. | O: Is FRZ-REG-04 scoped to the five allowlists of the REG-04 inventory, or to every allowlist in the repository? |
| FRZ-REG-05 | NOT DETERMINABLE | `qual_x_1` P3 file 21 of 21; `config_x_0..2` 199 passed; `compatx_0..3` 370 passed; `state_x_0..3` with two reds caused by the modified tree, both passing in `proof_state_x`; counter runs of the non-run evidence record on a clean tree (section 7). Against them: at NEW two nodes `tests/qualification/enterprise_campaign/s5_27/test_ecs_s5_27_campaign_b_closure.py::test_builder_check_is_green` and `::test_committed_output_equals_rebuild` are red with `refresh anchor moved: applications/lab_application/serving/fastapi_router.py:23` (run index addendum); a committed evidence anchor is stale. No known-red row names them; OD-AF-45 ruling 1 names 11 other ECS nodes. | Counter deltas in section 7. | O: Does a stale committed anchor of the ECS-S5-27 closure builder count as a stale inventory under FRZ-REG-05, or is it outside the row like the ECS nodes of OD-AF-45? (If it counts, the row is FAIL at NEW.) |
| FRZ-REG-06 | FAIL | See section 4. | Supporting nodes pass: `dima_nodes` and `qual_x_2` P4 file 21 of 21. | section 4 |
| FRZ-REG-07 | NOT DETERMINABLE | Environment manifest only (non-run evidence record section F). CI runs at NEW ran on fresh runner checkouts without a manifest of that form. The local lanes used a new venv but the tree was modified during 53 runs and the workflow extras were missing (run index sections 2-4), so they are not a clean-checkout proof. `test_qual_x_p5_clean_checkout_procedure_declares_partial` (`test_qual_x_p5_freeze_qualification_suite_assembly.py:227`, `qual_x_0`) passes: the procedure is declared PARTIAL. | No mapped change makes a clean checkout unnecessary. | E: the clean-checkout delta run at NEW (scope record, work package WP-A "local clean-checkout run"), recorded with fresh checkout, `git status` before and after, `uv.lock` hash, command and result. |
| FRZ-REG-08 | PASS (architecture part) | `dima_nodes`/`qual_x_2`: `test_qual_x_p4_pytest_mandatory_summary_skip_is_invalid_qualification`, `..._failure_is_test_failure`, `test_qual_x_p4_phys_preflight_non_ok_is_environment_issue`, `test_qual_x_p4_relational_missing_env_on_polluted_default_not_pass` (`:108-204`). Observed at NEW: missing extras in the lanes gave failures and errors, and attempt 1 of `ci full` 51553389970 ended in failure on a Docker pull error; neither became a PASS. | No mapped change weakens a classification gate. | none; live sub-row B excluded (X-1, OD-AF-27). The 140 skipped cases of the lanes were not classified one by one. |
| FRZ-REG-09 | NOT DETERMINABLE | `qual_x_1` catalog integrity and rollup (15 of 15), `pt_v03` EBH-5 248 of 248, `pt_b02`/`pt_v03` HARNESS-01 134 of 134: the invariants in these sets are held by executable gates. The row's set "critical invariant" is not enumerated; OD-AF-41 ruling 1 names REG-01, 02 and 03 only. | Gates above pass at NEW. | O: Does OD-AF-41 ruling 1 (scope is the Population E rollup; every other invariant is protected by its own FRZ row) apply to FRZ-REG-09 too? |
| FRZ-REG-10 | PASS | `qual_x_0`: `test_qual_x_p5_freeze_qualification_suite_assembly.py` 24 of 24 (`:61-274`), incl. `..._frz_reg_ledger_maps_all_reg_criteria` (`:75`), `..._mandatory_collectable_nodes_exist` (`:122`), `..._dimension_a_targets_cover_mandatory_collectable_proof_nodes` (`:274`). The suite is defined in `_p5_freeze_selection_catalog.py`. `PARTIAL_PLATFORM_GAP` entries (`:147`, `:269`, `:289`) state the evidence status of selections, not a missing definition. | The definition gates pass at NEW. | none |

## 4. FAIL rows

### FRZ-REG-06 (deterministic qualification tests)

- Severity: LOW (the severity DF-110 records for the underlying finding).
- Fact: the gate node `tests/unit/runtime/external_operations/test_tool_life_x_l3_r8_sqlite_durable_revocation_shared_store.py::test_l3r8_cross_process_terminal_wins_before_revocation` (`:521`, assertion `:535`) gave two outcomes on the same SHA. It failed in `ci full` 51549521490 at NEW with `outcomes=('error: OperationalError: disk I/O error', 'terminal')` (1 failed, 8106 passed, 3 skipped). `ci full` 51553389970 at NEW ended in success; the failure of its attempt 1 was another job (Docker pull).
- Reproduction: read the failed log of run 51549521490 (`gh run view 51549521490 --log-failed`). Not reproduced locally; DF-110 records 15 two-process races without reproduction.
- Cause key: `l3r8-cross-process-sqlite-ioerr`; DF-110 counts three occurrences on different SHAs before this candidate. Whether the SQLite error is a product robustness defect or a runner artifact is not established. The verdict rests on the observed difference of outcomes, not on a cause.
- Known-red row: none. DF-110 is in `AF/ARCH_FREEZE_DEFERRED_FINDINGS.md`.

## 5. Operator questions met

1. REG-04: Is FRZ-REG-04 scoped to the five allowlists of the REG-04 inventory, or to every allowlist in the repository?
2. REG-05: Does a stale committed anchor of the ECS-S5-27 closure builder count as a stale inventory under FRZ-REG-05, or is it outside the row like the ECS nodes of OD-AF-45?
3. REG-09: Does OD-AF-41 ruling 1 apply to FRZ-REG-09 too?

## 6. Document edits owed and unsupported claims

No gap class D-IN is assigned. A producer should apply these.

| place (`Q/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`) | unsupported or stale claim | text to add |
|---|---|---|
| FRZ-OBS-01..07 cells | every cited SHA is historical; OBS-04..07 cite control-plane evidence at `aabbddf4` | "State at `9d91c812`: see `AFS_W7_ROW_AUDIT_9D91C812_evidence/WP_K_ROW_AUDIT_VERDICT_9D91C812.md`." |
| FRZ-REG-01, 02, 03 cells | rollup reported passing at `112a1eb9` | "At `9d91c812` the rollup passed 7 of 7 (run `qual_x_1`)." |
| FRZ-REG-04 cell | "91 passed" carries no SHA | "At `9d91c812`: 6 of 6 REG-04 nodes passed (run `qual_x_2`)." |
| FRZ-REG-05 cell | counters are those of `026479a8` (890, 7640, 5510, 2130) | "At `9d91c812`: TENANT-X 891; COMPAT-X raw 7642, remainder 7641, surfaces 2132, legacy-projected 2035, exclusions 5510, unclassified 0; STATE-X 217." |
| FRZ-REG-10 cell | "P5 integrity batch 21 passed" is the P5-record count | "At `9d91c812`: 24 of 24 P5 assembly nodes passed (run `qual_x_0`)." |

Also stale, in code and therefore not a D-IN edit: the catalog row `CW-PLATFORM-FRZ-ROLLUP` still carries the disposition `EVIDENCE_REQUIRED`.

## 7. Family requirements named in the order

- REG-05 independent counter review: done, with limits. The repository pins at NEW equal the values of the non-run evidence record section C (891 in `tests/qualification/tenant_x/_replay_x_carrier_reconciliation.py:26`; 7641, 7642, 2132, 2035, 5510 in `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py:87-92`). Its JUnit files show COMPAT-X 95 cases and TENANT-X 41 cases with no failure or skip, and STATE-X 61 cases with 1 skip (`test_state_x_final_r1_r1_soundness.py:168`, baseline worktree absent). The counter gates recompute from source and compare with the pins, so the pins are accepted. Limits: no second recount of my own; CONFIG-X counters are counted by nobody; the attribution of the added COMPAT-X ids was not examined.
- REG-07 environment manifest: present (section F: Windows 11 10.0.26300, CPython 3.12.11, uv 0.13.4, `uv.lock` sha256 `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541`, clean tree). Clean-checkout delta run: not done; not met.
- Reliance on the 22 open nodes: no row relies on the 20 optional-SDK nodes (they pass with the extras installed, run index addendum). REG-05 involves the 2 red ECS-S5-27 nodes as stated in its row.

## 8. Own runs

Both on a clean worktree at HEAD `a804d6593a`, exit code 0, one pytest at a time, 12 test files, each once.

1. `uv run --extra dev-ci --extra dev-unit-cert pytest tests/integration/scenarios/test_obs_universal_spine_scenarios_e2e.py tests/integration/runtime/test_obs_diag_conformance_e2e.py tests/unit/runtime/attestation/test_boundary_emitter.py tests/unit/debug/test_afs_w7_05_receipt_tenant_scope.py tests/unit/runtime/architecture/test_harness_w5_typed_observability_transport_gate.py tests/unit/runtime/events/test_spine_consolidation.py tests/unit/runtime/events/test_w3c_trace_context.py tests/unit/runtime/diagnostics/test_ue_11f_observability_diagnostic_correlation.py tests/unit/runtime/observability/test_harden_3c_export_failure_semantics.py -q -rs -p no:randomly --basetemp=.tmp/pt/obs --junitxml=.tmp/w7rows/WP_K_obs.xml`: `74 passed, 2 warnings in 32.12s`. JUnit sha256 before redaction `7a632dae26bded2e068f7f985288e47735bafe3a1ac273089bab86df5e57d422`; published as `WP_K_obs.xml`.
2. `uv run --extra dev-ci --extra dev-unit-cert pytest tests/unit/architecture/test_ebh_2i_final_rescan_gate.py tests/unit/runtime/architecture/test_ue_9br1_runtime_event_legacy_retirement_gate.py tests/unit/runtime/events/test_evidence_persistence_boundary.py -q -rs -p no:randomly --basetemp=.tmp/pt/rg --junitxml=.tmp/w7rows/WP_K_reg.xml`: `43 passed in 18.22s`. JUnit sha256 before redaction `17c693acf86c544ca904833a225a7d7909eee37656c2096f08572448e554cec9`; published as `WP_K_reg.xml`.

## 9. Not checked

- No test outside the two own runs was executed by me; results of other runs were read from their JUnit files, or for `ci full` from the job results.
- Node counts at NEW were not compared with OLD.
- The delta was read for the files named above and by family mapping, not for every changed file.
- Allowlists outside the REG-04 inventory were located, not judged.
- The cause of the FRZ-REG-06 failure was not investigated.

## Leg 2 (2026-12-24): rows re-rated on the addendum 3 evidence

Item AFS-W7-05-P98. Candidate `9d91c8120c83b6de36e1d7f164f78e351ee97002`. Evidence: branch `afs-w7-05-p88-class-e-runs-2` at `8e934240c32155b0d6c51f8788e1157950b4aa57`, `AFS_W7_05_9D91C812_RUN_INDEX_ADDENDUM_3.md` and the `p88_*` files. Only FRZ-OBS-04 and FRZ-REG-07 are re-rated. No test or probe was run again in this leg.

| row | leg 1 | leg 2 | evidence file and node | reason |
|---|---|---|---|---|
| FRZ-OBS-04 | NOT DETERMINABLE | PASS | `p88_probe_boundary_task_id.py.txt` and `.log.txt` (probe, not a repository test; script sha256 equals the addendum value `ec1c9c81...`), addendum 3 sections 2 and 6; together with the leg 1 confirmed nodes (`pt_b01` `test_txp1_q01_*`, `test_txp1_q19_*`; `WP_K_obs` lineage, W3C trace and `ue_11f` correlation nodes) | The probe meets the substance of the closing action: clean checkout at the candidate, real `ExecutionBoundaryEmitter.maybe_emit` and `_build_event`, metadata `task_id` different from `request.task_id`, one event, `event.task_id` equal to `request.task_id` and not to the metadata value. The script has no `assert` and its exit code alone would prove nothing, so the verdict rests on the printed values, which I read. A node was my wording for how to observe the value; the row asks that correlation IDs are propagated, and this observation shows it for the one changed line (`boundary_emitter.py`, `task_id = str(state.request.task_id)`). The only production caller at the candidate is `intergrax/runtime/nexus/tools/invoker.py:1949`; the probe does not go through it, and the value does not depend on the caller. Limit: no repository test pins this value against a later change; one local Windows emission. |
| FRZ-REG-07 | NOT DETERMINABLE | NOT DETERMINABLE | addendum 3 sections 2-4; `p88_*.xml` (6, 260, 5, 29, 11 and 9 tests, no failure, error or skip); `p88_sync.log.txt` | The manifest meets the recording form asked for: newly created checkout at the candidate, `git status --porcelain` empty before and after, `uv.lock` sha256 equal to the candidate's, sync and run commands, exit codes. It is not the delta run. Its 18 files were chosen to close gaps of other rows; 10 of them are among the 200 test files added, modified or renamed between `026479a835588a281517cf302e390e6770b725bc` and the candidate (`git diff --name-only --diff-filter=AMR <old> <candidate> -- 'tests/**/test_*.py'`). The other 190 have no run in a newly created, unmodified checkout with a manifest at the candidate that I have read: the earlier local lanes ran in a modified or reused tree (leg 1; addendum 3 section 1) and the CI runner checkouts carry no such manifest. A new linked worktree instead of a new clone is not the reason. |

Exact closing action for FRZ-REG-07 (E): in a newly created checkout at the candidate, run the test files of the delta named by the command above (or record a decision of the deciding authority that names a smaller set as sufficient for this row), with the same manifest fields as addendum 3 section 2, the commands, exit codes and digests, and every red classified.

Package counts after leg 2: 17 rows, 12 PASS, 1 FAIL (REG-06), 4 NOT DETERMINABLE (REG-04 O, REG-05 O, REG-07 E, REG-09 O); the recorded exclusion of the REG-08 live sub-row is unchanged.
