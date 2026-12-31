# AFS-W7-05 targeted evidence for the second row ruling at M3 (AFS-W7-05-P433)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

This is a run and mapping record by a certifier and recorder. It rules on no row and changes no row status. A run at a commit with the same non-docs content as M3 is evidence about that content; it is not run `52758776104` and it does not turn a red of that run green.

`AFP` = `docs/project/maintainers/qualification/arch_freeze_program/`. `M3` = `af686cd497310f2133eae49caac86428a2a77546`. `E` = `AFP/w7_records/AFS_W7_05_SECOND_RULING_evidence/`.

## Identity and environment

- Tested commit of every run: `8302b12a8e5b9d37f2517d85fdad68f9fd82ebe9` (`development` at fetch time), branch `afs-w7-05-second-rulings-m3`. The only untracked content during the runs was `E`.
- `git diff --stat af686cd497310f2133eae49caac86428a2a77546 HEAD -- . ':(exclude)docs'` is empty. Differences under `docs/` are not empty; a test that reads documents reads the HEAD version.
- Local Windows 11, Python 3.12.11, no Docker, no xdist, one pytest at a time, 2026-12-30. No CI dispatch.
- Command prefix `P` (from `AFP/w6_audits/AFS_W6_13_M3_SUITE_RUNS_G9.md`):

```
uv run --frozen --extra dev-ci --extra dev-unit-cert --extra dev --extra mcp --extra integrations-postgresql --extra vector-chroma --extra llm-ollama --extra llm-langchain-ollama --extra llm-anthropic --extra llm-mistral --extra llm-gemini --extra llm-cohere-native --extra parsing-web --group platform-proofs-vpi-dataset pytest
```

- Flags `F`: `-q -p no:randomly --tb=short -rfsE --junitxml=E/<name>.xml`.
- Free RAM: 17.43 GB before T1, 17.58 GB before T2, 25.98 GB before T3. It was not measured immediately before T4, T5 and the builder check (deviation from the brief).
- `igx_goal test-claim` / `test-record` were not used: the brief names no goal id.

## Part A: targeted runs

| Run | Paths (after `P`, before `F`) | Exit | Tests | Passed | Failed | Errors | Skipped | Duration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | `tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py` | 0 | 12 | 12 | 0 | 0 | 0 | 100.24 s |
| T2 | `tests/qualification/state_x/test_state_x_final_r1_r1_soundness.py` (extra flag `-s`) | 0 | 39 | 39 | 0 | 0 | 0 | 190.04 s |
| T3 | `tests/unit/architecture/test_rw_typ_ratchet_baseline_unchanged_passes.py` | 0 | 1 | 1 | 0 | 0 | 0 | 2.64 s |
| T4 | `tests/qualification/ent_audit_x/unit/test_drift_regressed.py` | 0 | 3 | 3 | 0 | 0 | 0 | 1.04 s |
| T5 | `tests/qualification/tenant_x/test_tenant_x_p0_current_head.py`, `test_tenant_x_replay_carrier_reclassification.py`, `test_tenant_x_delta_scoped_gate.py` | 0 | 41 | 41 | 0 | 0 | 0 | 48.56 s |

S5-27 builder check: `uv run --frozen python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-27/build_campaign_b_closure.py --check`, exit 0, output `OK: committed files equal the rebuild` (`E/t5_s5_27_check.log`).

The builder was invoked once before that check with `--help`. It does not treat that as a help flag, so it ran in build mode and reported writing four files under `ECS-S5-27/`. `git status --short` immediately afterwards was empty.

T5 names: `AFP/w7_records/rows_m3_277d417a/WP_K_RERULING_T4.md:38` says "3 pinning files, 41 passed" without naming them. The three names are taken from `AFP/w7_records/AFS_W7_05_M3_REAUDIT_evidence/REG05_COUNTER_REVIEW_M3.md:26`. The builder check is named at `WP_K_RERULING_T4.md:39`.

### T2 baseline procedure

- Procedure followed: OD-AF-29 R21h (`AFP/operator_decisions/OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md:71`).
- `git worktree add --detach .tmp/state-x-r1r1-baseline 4ed4c01d3ce5417fc902ace213d3a4f53c9064bc` inside the certifier's own worktree; removed with `git worktree remove` after the run. The `igx-worktree` rule otherwise keeps worktrees outside `.tmp/`; the decision and the brief prescribe this path.
- `test_r1r1_q29_baseline_reproduction_performed` ran and passed. Its inner run in the baseline worktree printed `4 failed in 32.16s` (`E/t2_state_x_r1r1.log`): `test_q19_from_registry_requires_deadline_resolver_with_durable_budget`, `test_q11_llm_execute_passes_bounded_timeout_to_resilience`, `test_a5_worker_runtime_accepts_fake_port`, `test_r1_2_bridge_restore_with_fake_reader`. The errors read in that log include `UnboundLocalError`, `NameError` and `AttributeError` in the baseline code.
- The test asserts only that the inner return code is not zero (`test_state_x_final_r1_r1_soundness.py:165-184`), so the node alone does not distinguish the reason for the baseline failures.

### Files and digests

sha256 of the committed blob (equal to the working file at commit time). Line-ending conversion by Git can change the bytes of a checked-out copy.

| File under `E` | sha256 |
| --- | --- |
| `t1_ec04.xml` | `5ff933a1b9cd3039f155bdcc3ae42936e857605f70c5567455ef18e7489e1970` |
| `t2_state_x_r1r1.xml` | `08ad7303edae03adbadde7a162e0e419c96b941476b2b924cda09f97d7c116f3` |
| `t2_state_x_r1r1.log` | `f6846bd280368d0a28e0f0697bb0dfc20eb25b476c202bdab2620d71c1fce07b` |
| `t3_typ_ratchet.xml` | `55b0c8f112c8683a82f84c010c62f9427513f0b914f28cfa8cbc7c9e75a38d67` |
| `t4_drift_regressed.xml` | `9fbd6de6e53f7d178d6a03bd83214fe1f4a83dd58d314103984a04010bd13ad5` |
| `t5_tenant_x_pinning.xml` | `4f7c1a43f983a99f4ccb85d6ad61ff9ec6332ba7b965869133afc37467a80f04` |
| `t5_s5_27_check.log` | `e4e246d2e5f78efe1b88895ec7b898c396d663fbabe8dd263d3fa6a7eff46bd0` |
| `sec05_static_closure.txt` | `f599aea6f97dcf99561a3fa6a15f4979c64c4e3328873c354d0e5bf2f4444b1f` |
| `sec05_runtime_closure.txt` | `e01f0dfcd1ab60d1f86c6e739a30866248477197f9a2130c24e7834b7049b995` |

## Part B

### B1. FRZ-03: freeze selection against recorded results

Sources of the row's basis: `AFP/w7_records/rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md:49`, `AFP/w7_records/rows_m3_277d417a/WP_F_RERULING_T4.md:16` (36 modules, 612 passed, 57 mandatory nodes at the T4 candidate).

Selection: `tests/qualification/qual_x/_p5_freeze_selection_catalog.py`, `qual_x_p5_dimension_a_pytest_module_targets()` (lines 466-484, 36 modules) and the union of `qual_x_p5_delegated_node_ids` over the three delegated registries (lines 434-455, 57 nodes).

Answers:

- The selection does not include `test_ec04_compat_exact_delta_negative_controls.py`, and no `compat_x` module.
- None of the 57 nodes is one of the 9 `ebh_7` skips at M3: no selected module or node is under `tests/qualification/ebh_7/`. The 9 skips are in `test_ebh_7_w6_tenant_e2e_behavioral_gates.py` (4), `test_ebh_7_w7_cross_domain_behavioral_gates.py` (4) and `test_ebh_7_w9_dossier_gates.py` (1) (final run digest).
- Mapping of the 36 modules: 12 have a result in the final run; 1 more has a result only in Seg B; 2 more are listed as whole files in the replay profile of run `52577791260`; 21 have no recorded M3 module result (one of them, module 3, has a single node in the replay profile).
- Mapping of the 57 nodes: 35 are in files that passed whole in the final run (inferred from file totals; per-node JUnit of that run is not committed); 1 passed in Seg B; 21 have no result in the final run, in any committed G9 segment JUnit, or in the replay profile. A complete mapping is therefore not established.

Result sources searched: the final run digest `AFP/w7_records/AFS_W7_05_FINAL_CERT_RUN_52758776104_digest.json` (340 files); all nine JUnit files in `AFP/w6_audits/AFS_W6_13_M3_SUITE_RUNS_G9_evidence/` (Seg D2, E and F, named in the brief, contain none of the selection; Seg B does; Seg B ran at `b720306faec576efe7364718e733586bd1ba93c3`, recorded with an empty non-docs diff to M3); `docs/project/maintainers/qualification/ebh_7_p03_independent_replay/MANIFEST.json` (`pytest_profile.command`). Run `52577791260` is recorded with TEST = `M3`, replay head `5f0d22e11123658c1ed5bfa8634005c03097227d`, 760 passed, 9 skipped, 0 failed (`L3_REPLAY_RECORD.md:38`); no per-module split is committed. A local run of delegated nodes at `026479a835` exists (`AFP/w7_records/AFS_W7_05_M3_evidence/dima_runs.txt`, 57 passed); it is not an M3 result (`git diff --stat 026479a835 M3 -- . ':(exclude)docs'` is not empty).

Update 2026-12-30 (AFS-W7-05-P435): the 21 modules without a recorded M3 module result were run afterwards; see [module results](AFS_W7_05_FRZ03_MODULE_RESULTS_M3.md). The text and tables of this section are unchanged.

#### Modules (36)

Final run column: passed/failed/skipped of tests (shard). "Replay profile" names what the profile of run 52577791260 lists, not a per-module result.

| # | Module | Mandatory nodes | Final run 52758776104 (passed/failed/skipped of tests) | Seg XML | Replay profile (run 52577791260) |
|---|---|---|---|---|---|
| 1 | `tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py` | 0 | not in run | - | - |
| 2 | `tests/unit/architecture/test_ebh_2a_public_contract_boundary_gate.py` | 0 | not in run | - | whole file |
| 3 | `tests/unit/architecture/test_ebh_2i_final_rescan_gate.py` | 0 | not in run | - | 1 node(s) |
| 4 | `tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py` | 0 | not in run | - | - |
| 5 | `tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py` | 0 | not in run | - | whole file |
| 6 | `tests/unit/runtime/architecture/test_harness_w5_typed_observability_transport_gate.py` | 0 | not in run | - | - |
| 7 | `tests/unit/runtime/architecture/test_ue_9br1_runtime_event_legacy_retirement_gate.py` | 0 | not in run | - | - |
| 8 | `tests/unit/runtime/events/test_evidence_persistence_boundary.py` | 0 | not in run | - | - |
| 9 | `tests/unit/runtime/architecture/test_ebh_2f_r2_integration_plugin_contract_typing_gate.py` | 0 | not in run | - | - |
| 10 | `tests/qualification/qual_x/test_qual_x_p2_negative_ingress_matrix.py` | 2 | 6/0/0 of 6 (qual-other) | - | - |
| 11 | `tests/qualification/control_planes/ctrl_x/test_ctrl_x_r3_r2_tenant_scope_fail_closed.py` | 1 | 6/0/0 of 6 (qual-other) | - | - |
| 12 | `tests/qualification/control_planes/ctrl_x/test_ctrl_x_r1_security_composition.py` | 1 | 7/0/0 of 7 (qual-other) | - | 1 node(s) |
| 13 | `tests/unit/runtime/governance/test_gr2_execution_admission_governance.py` | 1 | not in run | - | - |
| 14 | `tests/unit/runtime/governance/test_multi_agent_coordination_collaborative_authority.py` | 2 | not in run | - | - |
| 15 | `tests/unit/runtime/governance/test_gr3_canonical_inner_enforcement.py` | 1 | not in run | - | - |
| 16 | `tests/unit/runtime/governance/test_gr2_r3_root_execution_launcher.py` | 1 | 7/0/0 of 7 (rest) | - | - |
| 17 | `tests/unit/tools/test_qualified_tool_invocation_resolver.py` | 3 | not in run | - | - |
| 18 | `tests/qualification/existing_capability_configuration/test_configuration_realization_certification.py` | 3 | not in run | - | - |
| 19 | `tests/qualification/tenant_x/test_tenant_x_r2_fast.py` | 1 | not in run | - | - |
| 20 | `tests/qualification/tenant_x/test_tenant_x_r4_fast.py` | 1 | not in run | - | - |
| 21 | `tests/unit/runtime/nexus/tools/test_harness_w4_r1_production_tool_admission_behavior.py` | 1 | not in run | seg-b: 4/4 passed | - |
| 22 | `tests/unit/runtime/governance/test_control_plane_mutation_approval.py` | 2 | not in run | - | - |
| 23 | `tests/unit/runtime/governance/test_control_plane_mutation_authorization.py` | 2 | not in run | - | - |
| 24 | `tests/qualification/inspect_01/test_inspect_01b_c1_governance_integrity.py` | 2 | 16/0/0 of 16 (qual-other) | - | - |
| 25 | `tests/qualification/tenant_x/test_tenant_x_final_fast.py` | 1 | not in run | - | - |
| 26 | `tests/qualification/tenant_x/test_tenant_x_final_current_head.py` | 1 | not in run | - | - |
| 27 | `tests/qualification/harness_01/test_harness_01_gates.py` | 0 | not in run | - | - |
| 28 | `tests/qualification/qual_x/test_qual_x_p3_inventory_allowlist_recovery_integrity.py` | 0 | 21/0/0 of 21 (qual-other) | - | - |
| 29 | `tests/qualification/state_x/test_state_x_r1_checkpoint_resume_terminal.py` | 3 | 24/0/0 of 24 (qual-other) | - | - |
| 30 | `tests/qualification/state_x/test_state_x_r4_task_checkpoint_restore.py` | 2 | 27/0/0 of 27 (qual-other) | - | - |
| 31 | `tests/qualification/state_x/test_state_x_r6_recovery_branching.py` | 2 | 42/0/0 of 42 (qual-other) | - | - |
| 32 | `tests/qualification/trace_x/test_trace_x_p1_identity_causality.py` | 1 | not in run | - | - |
| 33 | `tests/qualification/trace_x/test_trace_x_p4_r1_recorder_tenant.py` | 2 | not in run | - | - |
| 34 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py` | 21 | 21/0/0 of 21 (qual-other) | - | - |
| 35 | `tests/qualification/qual_x/test_qual_x_reg04_allowlist_minimality.py` | 0 | 6/0/0 of 6 (qual-other) | - | - |
| 36 | `tests/qualification/qual_x/test_qual_x_p5_freeze_qualification_suite_assembly.py` | 0 | 24/0/0 of 24 (qual-other) | - | - |

#### Mandatory nodes (57)

| # | Node | M3 result source |
| --- | --- | --- |
| 1 | `tests/qualification/qual_x/test_qual_x_p2_negative_ingress_matrix.py::test_qual_x_p2_g1_runtime_policy_admission_rejects_blank_tenant_before_evaluator` | final run: file all passed (by file total) |
| 2 | `tests/qualification/control_planes/ctrl_x/test_ctrl_x_r3_r2_tenant_scope_fail_closed.py::test_r3_r2_defense_plugin_tenant_fail_closed_before_inspect` | final run: file all passed (by file total) |
| 3 | `tests/qualification/control_planes/ctrl_x/test_ctrl_x_r1_security_composition.py::test_r1_sec_05_tenant_scoped_fail_closed_defense_still_blocks` | final run: file all passed (by file total) |
| 4 | `tests/unit/runtime/governance/test_gr2_execution_admission_governance.py::test_gr2_pluggable_policy_port_allow_vs_deny_without_consumer_change` | NO RESULT (replay profile: not listed) |
| 5 | `tests/unit/runtime/governance/test_multi_agent_coordination_collaborative_authority.py::test_policy_allow_cannot_override_authority_deny` | NO RESULT (replay profile: not listed) |
| 6 | `tests/unit/runtime/governance/test_multi_agent_coordination_collaborative_authority.py::test_deny_has_zero_downstream_effects_with_collaborative_workspace` | NO RESULT (replay profile: not listed) |
| 7 | `tests/qualification/qual_x/test_qual_x_p2_negative_ingress_matrix.py::test_qual_x_p2_q05_policy_deny_blocks_intake_without_physical_dispatch` | final run: file all passed (by file total) |
| 8 | `tests/unit/runtime/governance/test_gr3_canonical_inner_enforcement.py::test_deny_and_require_human_execute_zero_effects` | NO RESULT (replay profile: not listed) |
| 9 | `tests/unit/runtime/governance/test_gr2_r3_root_execution_launcher.py::test_launcher_deny_skips_intake[root.execution.agent]` | final run: file all passed (by file total) |
| 10 | `tests/unit/tools/test_qualified_tool_invocation_resolver.py::test_resolve_rejects_blank_tenant_before_catalog_request[]` | NO RESULT (replay profile: not listed) |
| 11 | `tests/unit/tools/test_qualified_tool_invocation_resolver.py::test_qualified_material_request_rejects_blank_tenant_at_contract` | NO RESULT (replay profile: not listed) |
| 12 | `tests/unit/tools/test_qualified_tool_invocation_resolver.py::test_resolve_rejects_non_basemodel_material_before_catalog_request` | NO RESULT (replay profile: not listed) |
| 13 | `tests/qualification/existing_capability_configuration/test_configuration_realization_certification.py::test_cert_a02_authorization_deny_zero_downstream` | NO RESULT (replay profile: not listed) |
| 14 | `tests/qualification/existing_capability_configuration/test_configuration_realization_certification.py::test_cert_t04_strategy_output_tenant_widening_rejected` | NO RESULT (replay profile: not listed) |
| 15 | `tests/qualification/existing_capability_configuration/test_configuration_realization_certification.py::test_cert_p03_strategy_output_provider_mismatch_rejected` | NO RESULT (replay profile: not listed) |
| 16 | `tests/qualification/tenant_x/test_tenant_x_r2_fast.py::test_tx_r2_q05_adversarial_cross_tenant_credential_broker` | NO RESULT (replay profile: not listed) |
| 17 | `tests/qualification/tenant_x/test_tenant_x_r4_fast.py::test_tx_r4_q07_adversarial_background_identity` | NO RESULT (replay profile: not listed) |
| 18 | `tests/unit/runtime/nexus/tools/test_harness_w4_r1_production_tool_admission_behavior.py::test_w4_r1_reject_second_invocation_without_physical_executor_call` | seg-b: passed |
| 19 | `tests/unit/runtime/governance/test_control_plane_mutation_approval.py::test_cpma_2_non_user_approver_rejected` | NO RESULT (replay profile: not listed) |
| 20 | `tests/unit/runtime/governance/test_control_plane_mutation_approval.py::test_cpma_4_wrong_tenant_approver_rejected` | NO RESULT (replay profile: not listed) |
| 21 | `tests/unit/runtime/governance/test_control_plane_mutation_authorization.py::test_cp2_deny_preserved` | NO RESULT (replay profile: not listed) |
| 22 | `tests/unit/runtime/governance/test_control_plane_mutation_authorization.py::test_cp4_missing_principal_fail_closed` | NO RESULT (replay profile: not listed) |
| 23 | `tests/qualification/inspect_01/test_inspect_01b_c1_governance_integrity.py::test_c1_q2_cross_tenant_same_execution_id_fail_closed` | final run: file all passed (by file total) |
| 24 | `tests/qualification/inspect_01/test_inspect_01b_c1_governance_integrity.py::test_c1_q1_tenant_filtered_by_governance_read_port` | final run: file all passed (by file total) |
| 25 | `tests/qualification/tenant_x/test_tenant_x_final_fast.py::test_tx_final_q03_adversarial_matrix_f1_f10_closed_world` | NO RESULT (replay profile: not listed) |
| 26 | `tests/qualification/tenant_x/test_tenant_x_final_current_head.py::test_tx_final_head_q01_final_ready_for_audit` | NO RESULT (replay profile: not listed) |
| 27 | `tests/qualification/state_x/test_state_x_r1_checkpoint_resume_terminal.py::test_r1_q04_empty_snapshot_reject_malformed` | final run: file all passed (by file total) |
| 28 | `tests/qualification/state_x/test_state_x_r1_checkpoint_resume_terminal.py::test_r1_q11_stale_revision_reject_stale` | final run: file all passed (by file total) |
| 29 | `tests/qualification/state_x/test_state_x_r1_checkpoint_resume_terminal.py::test_r1_q07_snapshot_tenant_mismatch_reject_tenant` | final run: file all passed (by file total) |
| 30 | `tests/qualification/state_x/test_state_x_r4_task_checkpoint_restore.py::test_r4_q05_empty_task_snapshot_rejected` | final run: file all passed (by file total) |
| 31 | `tests/qualification/state_x/test_state_x_r4_task_checkpoint_restore.py::test_r4_q08_snapshot_task_mismatch_rejected` | final run: file all passed (by file total) |
| 32 | `tests/qualification/state_x/test_state_x_r6_recovery_branching.py::test_r6_q05_resume_preserves_logical_run_identity` | final run: file all passed (by file total) |
| 33 | `tests/qualification/state_x/test_state_x_r6_recovery_branching.py::test_r6_q07_resume_historical_execution_lineage_preserved` | final run: file all passed (by file total) |
| 34 | `tests/qualification/trace_x/test_trace_x_p1_identity_causality.py::test_txp1_q05_tenant_equality_enforced_on_causal_fact` | NO RESULT (replay profile: not listed) |
| 35 | `tests/qualification/trace_x/test_trace_x_p4_r1_recorder_tenant.py::test_txp4r1_q06_sequential_tenant_isolation` | NO RESULT (replay profile: not listed) |
| 36 | `tests/qualification/trace_x/test_trace_x_p4_r1_recorder_tenant.py::test_txp4r1_ten_l4_stale_tenant_cleared_without_recorder` | NO RESULT (replay profile: not listed) |
| 37 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_start_head_documented` | final run: file all passed (by file total) |
| 38 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_in_scope_environment_owners_are_unique` | final run: file all passed (by file total) |
| 39 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_owner_ssot_modules_exist` | final run: file all passed (by file total) |
| 40 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_r1_sqlite_mandatory_gate_cannot_pass_while_blocker` | final run: file all passed (by file total) |
| 41 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_r1_sqlite_missing_http_reproduction_is_not_executed` | final run: file all passed (by file total) |
| 42 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_relational_env_isolates_path_from_default` | final run: file all passed (by file total) |
| 43 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_relational_missing_env_on_polluted_default_not_pass` | final run: file all passed (by file total) |
| 44 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_relational_forbidden_fallback_to_default_when_env_set` | final run: file all passed (by file total) |
| 45 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_phys_preflight_non_ok_is_environment_issue` | final run: file all passed (by file total) |
| 46 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_phys_preflight_ok_prerequisite_only_not_full_phys_pass` | final run: file all passed (by file total) |
| 47 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_backend_builder_returns_skip_reason_when_preflight_blocks` | final run: file all passed (by file total) |
| 48 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_pytest_mandatory_summary_skip_is_invalid_qualification` | final run: file all passed (by file total) |
| 49 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_pytest_mandatory_summary_failure_is_test_failure` | final run: file all passed (by file total) |
| 50 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_pytest_mandatory_summary_all_passed_is_pass` | final run: file all passed (by file total) |
| 51 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_p4_gate_nodes_are_collectable` | final run: file all passed (by file total) |
| 52 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_w2_c_disposition_r3_remediated_test_hygiene` | final run: file all passed (by file total) |
| 53 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_determinism_repeat_r1_disposition_snapshot_stable` | final run: file all passed (by file total) |
| 54 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_determinism_repeat_sqlite_header_classifier_stable` | final run: file all passed (by file total) |
| 55 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_synthetic_stale_mandatory_node_would_fail_collectability` | final run: file all passed (by file total) |
| 56 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_clean_checkout_procedure_declares_partial_verification` | final run: file all passed (by file total) |
| 57 | `tests/qualification/qual_x/test_qual_x_p4_determinism_environment_classification_reproducibility.py::test_qual_x_p4_live_preflight_contract_matches_platform` | final run: file all passed (by file total) |

### B2. SEC-05: identity between `277d417a70050850833c078bab1818be92d36145` and `M3`

Answer: **No** for the full static import closure. The test file and the test-side files are byte-identical.

- Byte-identical (`git diff --stat 277d417a70050850833c078bab1818be92d36145 af686cd497310f2133eae49caac86428a2a77546 -- <paths>` is empty): `tests/integration/runtime/sandbox/reference_substrate/` (including `test_reference_physical_egress_qualification.py`), `tests/integration/providers/sandbox_host`, `conftest.py`, `tests/conftest.py`, `tests/integration/runtime/conftest.py`, `pyproject.toml`, `uv.lock`.
- Static closure method: AST walk of every import statement at any scope, followed transitively through repository files including package `__init__.py` files. Seeds: the test file, the `conftest.py` and `__init__.py` files on its path, and `tests/integration/runtime/diag_final_otel_support.py` (`pytest_plugins`, `tests/integration/runtime/conftest.py:9`). Result: 5304 files, 5222 of them under `intergrax/` (`E/sec05_static_closure.txt`).
- 36 files of that closure differ between the two commits (83 non-docs files differ in total), all under `intergrax/`:
  - `applications/_shared/`: `application_owned_tool_conformance.py`, `application_owned_tool_wiring.py`, `harness_host_runtime.py`, `mcp_server_engine.py`
  - `integrations/_shared/cloud_task_queue.py`, `queueing/providers/celery/celery_task_queue.py`, `queueing/task_index.py`
  - `runtime/nexus/errors/tool_scope_violation_error.py`, `runtime/nexus/tools/invoker.py`, `runtime/task/host_tenant_gate.py`, `runtime/task/nexus_worker_execution.py`, `runtime/task/worker_bootstrap.py`
  - `tools/core/run_tenant_handler.py`, `tools/registry/runtime.py`, `tools/providers/codecraft/service.py`
  - `tools/providers/{database,document,eval,graph,interaction,message_bus,notify,records,vector_store}/handlers.py`
  - `tools/providers/rag/`: `graph_maintenance_handler.py`, `graph_maintenance_service.py`, `handler.py`, `index_lifecycle_handler.py`, `ingest_handler.py`, `ingest_job_handler.py`, `ingest_job_service.py`, `ingest_service.py`, `lifecycle_handler.py`, `list_collections_handler.py`, `preview_handler.py`, `run_tenant.py`
- Narrower measurement: importing the test module on Windows at the tested commit loads 86 repository files (`E/sec05_runtime_closure.txt`); 0 of them differ. This covers import time only, on one platform.
- Not established: which of the 36 changed files the test bodies execute on Linux; dynamic imports are not followed by the static walk.

### B3. SHA binding of OD-AF-29 R21h

The record carries no SHA binding for the R21h tolerance: it names no candidate, pin or run to which the tolerance is limited. The only SHA in the ruling is the baseline commit, `OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md:71`:

> Ruled: "(a) KNOWN_RED class ENV (I-8) for the five Redis nodes with reopen condition "Redis service available" (same shape as R11); the q29 node: create the baseline worktree at 4ed4c01d under `.tmp/state-x-r1r1-baseline` and run it (E)."

Line 26 says "The SHA values are named in a later addendum, not in this record", about the G2 values of the fix-pack. No other file under `AFP/operator_decisions/` mentions R21h. `AFP/KNOWN_RED_REGISTER.md:143-153` carries the five entries and states that they do not cover the baseline node.

AUD-07 identity is covered by T4.
