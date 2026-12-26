# AFS-W7-05 red-set addendum at T4 (AFS-W7-05-P302)

T4 = `277d417a70050850833c078bab1818be92d36145`. The local runs were made on 2026-12-26 on Windows, on a tree that differs from T4 only in identity-allowlisted records.

## Red set of record at T4 (I-8)

By Operator decision OD-AF-81 this addendum, with OD-AF-79 and OD-AF-83, is the classification record of the reds at T4 until CLOSED. `known_red_register.v1.json` lags it: KR-31 reads `FIXED` with `measured_red_count` 0, which is not true for the three nodes of section 1. The register and its gate test are updated after CLOSED. This addendum changes no register class, adds no tolerance beyond OD-AF-79 and OD-AF-83 and claims no PASS of M3 or B6.

A. Known reds at T4, class `OUT` by Operator decision: the 3 nodes of section 1 (OD-AF-79) and the `prod_q` ext4 probe node of section 3 (OD-AF-83).

B. Not red in the qualification environment, cause `ENV`, proof attached: the 19 `pdc_x/d3` nodes (green with the four provider extras; class of KR-21).

C. Repaired and green: the `prod_q` d7 node, ECS-S3-09 and the ten `ebh_7` nodes of section 6 (the 12 enumerated nodes of this group). The 17 `compat_x` nodes of section 5 were repaired by PR #2350 and are not among the 42 nodes enumerated in section 7.

D. Already classed `OUT` by rows of the register: KR-12 (`dist_scale_x`), KR-48 to KR-51 (ECS campaign tests).

Every failed node of the runs named here is in A, B, C or D. Unclassified: 0.

The wording is the M3 delegate's, with two additions that the enumeration in section 7 needs: group D (nodes that existing register rows already class `OUT`), and the ten `ebh_7` nodes as members of group C (section 6). The `prod_q` ext4 probe node stands in group A, not in B where the delegate's wording had it (OD-AF-83).
No pin record may cite KR-31 as current green evidence.

## 1. Impact-map nodes (KR-31), classed OUT by OD-AF-79, register class not changed

- `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py::test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check`
- `tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py::test_every_pdc_touched_product_module_maps_to_at_least_one_check`
- `tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py::test_synthetic_mcp_rc_range_leaves_no_pdc_touched_product_module_unmapped`

The register row KR-31 still reads `FIXED` with `measured_red_count` 0. That is no longer true: the three nodes are red at T4. Decisions: `operator_decisions/OD-AF-79-PDC-X-IMPACT-MAP-OUT-2026-12-26.md` and `operator_decisions/OD-AF-81-T4-RED-SET-RECORD-FORM-2026-12-26.md`; deferred work: DF-234 (impact map) and DF-235 (register and gate test).

## 2. `pdc_x/d3` nodes, cause ENV (provider extras not installed)

19 nodes are red in a venv without the provider extras (19 failed, 255 passed, 11 skipped), log `evidence_t4/pdc_x_d3_without_extras.txt`:

- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[claude/stream_messages:normal]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[claude/stream_messages:length]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[claude/stream_messages:refusal]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[mistral/stream_messages:normal]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[mistral/stream_messages:length]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[mistral/stream_messages:content_filter]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/stream_messages:normal]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/stream_messages:length]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/stream_messages:content_filter]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/generate_messages:normal]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/generate_messages:length]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/generate_messages:content_filter]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/stream_messages:normal]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/stream_messages:length]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/stream_messages:content_filter]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/generate_messages:normal]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/generate_messages:length]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/generate_messages:content_filter]`
- `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_gemini_prompt_block_is_a_content_filter_not_an_empty_success`

Proving run, same tree, `uv run --frozen --extra llm-anthropic --extra llm-mistral --extra llm-gemini --extra llm-cohere-native pytest tests/qualification/pdc_x/d3 -v`:
285 passed, 0 failed, 0 skipped, log `evidence_t4/pdc_x_d3_with_extras.txt`. CI run 51969581397 failed 16 of these nodes: it installs `anthropic`, so the three `claude/stream_messages` nodes passed there. They are red only where that extra is missing, as in the local run above. An earlier "48 passed, 4 skipped" figure has no stored log and is replaced by the 285-passed run.

## 3. `prod_q` ext4 probe node, class OUT (test defect)

- `tests/qualification/prod_q/test_prod_q_r1_r7_q_od_r2_03_single_node_production_profile_v1_gate.py::test_od_r2_03_profile_02_ext4_probe_not_target_verified_off_linux`

This is a test defect: the test has no Linux skip guard. It asserts `probe.applicable is False`, and `probe_linux_ext4_mount_for_path` (`intergrax/applications/_shared/single_node_production_profile_v1.py`) returns that only when `sys.platform != "linux"`,
so the node is red on Linux (CI run 51969581397) and green on Windows. The product behaviour is correct. Supporting evidence only, the Windows run: 1 passed, log `evidence_t4/prod_q_ext4_probe_windows.txt`.
Decision: `operator_decisions/OD-AF-83-PRODQ-EXT4-PROBE-OUT-2026-12-26.md`; deferred repair: DF-239.

## 4. ECS-S3-09 repaired gate-file record

`tests/qualification/enterprise_campaign/s3_09` (the repaired record is checked by `test_ecs_s3_09_a5_006_gate_files.py`): 60 passed on Windows, log `evidence_t4/ecs_s3_09_windows.txt`. No CI run of this branch covers the node; the single file was also run by itself with the docs tests, per-node log `evidence_t4/ecs_s3_09_a5_006_gate_files_windows.txt`.

## 5. COMPAT-X (KR-15) and prod_q d7

- The 17 `compat_x` nodes repaired by `615d34a1c8` (PR #2350) are green: CI run 51979871987 at `db4ad6f205` (`compat_x` 435 passed).
- The `prod_q` d7 test race (class TEST-DEFECT, repaired by PR #2350 in `test_prod_q_p0_integrity.py`) is green: CI run 51979871987 (five repetitions, 37 passed each). Run 51976531213 is the red reproduction before the repair (the d7 node failed in all fifteen repetitions), and run 51977926968 is a diagnostic probe without pytest; neither is a green proof.

## 6. `ebh_7` nodes of run 51969581397

The ten `ebh_7` nodes failed there because the EBH-7 records still named the previous candidate. They are green after the re-pin to T4: replay run 51984358924 (760 passed, 9 skipped, 0 failed) and a local run of `tests/qualification/ebh_7` (440 passed, 9 skipped).

## 7. Enumeration of CI run 51969581397 (head `7c5f48951a`)

42 failed nodes: A 4, B 16, C 12, D 10. Unclassified: 0. Group B also holds the three `claude` nodes of section 2, red only in the local run without extras, which makes 19 `pdc_x/d3` nodes.

| # | Node | Group | Class | Proof reference |
| --- | --- | --- | --- | --- |
| 1 | `tests/qualification/dist_scale_x/test_dist_scale_x_p4_qualification_batch.py::test_dist_scale_x_p4_consolidated_batch_passes` | D | class OUT (register) | KR-12; AF-PKG2-KR-43 |
| 2 | `tests/qualification/dist_scale_x/test_dist_scale_x_p6_qualification_batch.py::test_dist_scale_x_p6_consolidated_batch_passes` | D | class OUT (register) | KR-12; AF-PKG2-KR-43 |
| 3 | `tests/qualification/enterprise_campaign/s3_09/test_ecs_s3_09_a5_006_gate_files.py::test_every_listed_path_is_tracked_and_has_a_basis` | C | repaired, green | section 4; `evidence_t4/ecs_s3_09_a5_006_gate_files_windows.txt` |
| 4 | `tests/qualification/enterprise_campaign/s5_31/test_ecs_s5_31_requalification_bindings.py::test_owner_references_and_quotes_resolve` | D | class OUT (register) | KR-48; OD-AF-45 |
| 5 | `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_32_campaign_c_dossier.py::test_committed_output_equals_builder_output` | D | class OUT (register) | KR-49; OD-AF-45 |
| 6 | `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py::test_committed_output_equals_builder_output` | D | class OUT (register) | KR-50; OD-AF-45 |
| 7 | `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py::test_committed_register_is_valid_and_closed_world` | D | class OUT (register) | KR-50; OD-AF-45 |
| 8 | `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py::test_check_mode_detects_drift` | D | class OUT (register) | KR-50; OD-AF-45 |
| 9 | `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py::test_check_mode_is_line_ending_independent` | D | class OUT (register) | KR-50; OD-AF-45 |
| 10 | `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py::test_no_open_row_waits_on_a_roadmap_item_that_is_done` | D | class OUT (register) | KR-50; OD-AF-45 |
| 11 | `tests/qualification/enterprise_campaign/s6_01/test_ecs_s6_01_joint_qualification_gate.py::test_ecs_s6_01_joint_qualification_revision_allows_metadata_only_follow_up` | D | class OUT (register) | KR-51; OD-AF-45 |
| 12 | `tests/qualification/prod_q/test_prod_q_p0_integrity.py::test_prod_q_p0_int_d7_timeout_terminates_owned_child_after_parent_exits` | C | repaired, green | section 5; run 51979871987 |
| 13 | `tests/qualification/prod_q/test_prod_q_r1_r7_q_od_r2_03_single_node_production_profile_v1_gate.py::test_od_r2_03_profile_02_ext4_probe_not_target_verified_off_linux` | A | class OUT | OD-AF-83; section 3 |
| 14 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[mistral/stream_messages:normal]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 15 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[mistral/stream_messages:length]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 16 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[mistral/stream_messages:content_filter]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 17 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/stream_messages:normal]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 18 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/stream_messages:length]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 19 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/stream_messages:content_filter]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 20 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/generate_messages:normal]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 21 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/generate_messages:length]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 22 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/generate_messages:content_filter]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 23 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/stream_messages:normal]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 24 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/stream_messages:length]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 25 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/stream_messages:content_filter]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 26 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/generate_messages:normal]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 27 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/generate_messages:length]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 28 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/generate_messages:content_filter]` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 29 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_gemini_prompt_block_is_a_content_filter_not_an_empty_success` | B | cause ENV | section 2; `evidence_t4/pdc_x_d3_with_extras.txt` |
| 30 | `tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py::test_every_pdc_touched_product_module_maps_to_at_least_one_check` | A | class OUT | OD-AF-79; section 1 |
| 31 | `tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py::test_synthetic_mcp_rc_range_leaves_no_pdc_touched_product_module_unmapped` | A | class OUT | OD-AF-79; section 1 |
| 32 | `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py::test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check` | A | class OUT | OD-AF-79; section 1 |
| 33 | `tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py::test_b6_f10_normative_certification_computed` | C | repaired, green | section 6; replay run 51984358924 |
| 34 | `tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py::test_b6_f10_matrix_markdown_matches_generated` | C | repaired, green | section 6; replay run 51984358924 |
| 35 | `tests/qualification/ebh_7/test_ebh_7_certification_ssot_gates.py::test_ebh7_closure_ten_xdm_evidence_ssot` | C | repaired, green | section 6; replay run 51984358924 |
| 36 | `tests/qualification/ebh_7/test_ebh_7_closure_evidence_audit_gates.py::test_ebh7_closure_evidence_audit_zero_open_findings` | C | repaired, green | section 6; replay run 51984358924 |
| 37 | `tests/qualification/ebh_7/test_ebh_7_closure_evidence_audit_gates.py::test_ebh7_closure_evidence_audit_markdown_matches_ssot` | C | repaired, green | section 6; replay run 51984358924 |
| 38 | `tests/qualification/ebh_7/test_ebh_7_closure_evidence_audit_gates.py::test_ebh7_closure_evidence_audit_open_register_empty` | C | repaired, green | section 6; replay run 51984358924 |
| 39 | `tests/qualification/ebh_7/test_ebh_7_closure_evidence_audit_gates.py::test_ebh7_gate_findings_resolution_complete` | C | repaired, green | section 6; replay run 51984358924 |
| 40 | `tests/qualification/ebh_7/test_ebh_7_gate_finding_resolution_adversarial.py::test_ebh7_f09_registry_integrity_passes` | C | repaired, green | section 6; replay run 51984358924 |
| 41 | `tests/qualification/ebh_7/test_ebh_7_p03_b5_immutable_gates.py::test_b5_executable_identity_test_vs_replay_head` | C | repaired, green | section 6; replay run 51984358924 |
| 42 | `tests/qualification/ebh_7/test_ebh_7_p03_b5_immutable_gates.py::test_b5_cli_all_pre_pytest_exit_zero` | C | repaired, green | section 6; replay run 51984358924 |

The failed batch node `test_dist_scale_x_p4_consolidated_batch_passes` prints ten nodes from its inner pytest process. They are part of that node, covered by KR-12 (group D), and not counted again:

- `tests/qualification/dist_scale_x/p4_physical_faults.py::test_p4_f_storage_pg_pause_surfaces_write_error`
- `tests/qualification/dist_scale_x/p4_physical_faults.py::test_p4_f_event_injected_append_outage_fail_closed`
- `tests/qualification/dist_scale_x/p4_physical_crash.py::test_p4_g_crash_boundary_durable_state[G-01]`
- `tests/qualification/dist_scale_x/p4_physical_crash.py::test_p4_g_crash_boundary_durable_state[G-02]`
- `tests/qualification/dist_scale_x/p4_physical_crash.py::test_p4_g_crash_boundary_durable_state[G-03]`
- `tests/qualification/dist_scale_x/p4_physical_crash.py::test_p4_g_crash_boundary_durable_state[G-04]`
- `tests/qualification/dist_scale_x/p4_physical_crash.py::test_p4_g_crash_boundary_durable_state[G-05]`
- `tests/qualification/dist_scale_x/p4_physical_crash.py::test_p4_g_crash_boundary_durable_state[G-06]`
- `tests/qualification/dist_scale_x/p4_physical_restart.py::test_p4_h_sigkill_then_recovery_continuation`
- `tests/qualification/dist_scale_x/wl_05_persistence_heavy.py::test_wl05_persistence_heavy_baseline`

Later runs relied on: 51976531213 (only the d7 node failed, group C), 51979871987 and 51984358924 (no failed node).

## 8. Rows with no node ids

KR-12 (`dist_scale_x`) keeps no node ids: the sources give a count of 3 and name no nodes, so none are invented.

## Correction note (AFS-W7-05-P325, 2026-12-26, append-only)

CI run 51969581397 tested SHA `d3fd1274c9`. The value `7c5f48951a` in the heading of section 7 is the run's branch head, not the
tested SHA. Source: `w7_records/rows_m3_277d417a/W7_CARRY_FORWARD_T3_T4.md`, section 6 point 1. No line above is changed.
