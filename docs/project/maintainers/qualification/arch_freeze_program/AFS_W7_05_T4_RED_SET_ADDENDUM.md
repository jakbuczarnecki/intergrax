# AFS-W7-05 red-set addendum at T4 (AFS-W7-05-P302)

T4 = `277d417a70050850833c078bab1818be92d36145`. The runs below were made on 2026-12-26 on Windows, on a tree that differs from T4 only in identity-allowlisted records.
This record lists node ids and proofs for the reds that the known-red register does not carry as `ENV` or `OUT` rows. It is not a register row, sets no register class and claims no PASS of M3 or B6.

## Why these are not register rows

A new tolerated row, a lowered status or a new node list in `known_red_register.v1.json` is refused by the merge guard as Operator tier. A new row or a new `OUT` id also fails
`tests/unit/docs/test_known_red_classification.py` (it pins 57 rows and the `OUT` ids), and that file is outside the identity allowlist, so editing it would replace T4. The register
receives evidence and note text only (KR-15, KR-21, KR-31).

## 1. Impact-map nodes (KR-31), classed OUT by OD-AF-79, register class not changed

- `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py::test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check`
- `tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py::test_every_pdc_touched_product_module_maps_to_at_least_one_check`
- `tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py::test_synthetic_mcp_rc_range_leaves_no_pdc_touched_product_module_unmapped`

The register row KR-31 still reads `FIXED` with `measured_red_count` 0. That is no longer true: the three nodes are red at T4. Decision: `operator_decisions/OD-AF-79-PDC-X-IMPACT-MAP-OUT-2026-12-26.md`; deferred work: DF-234.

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
285 passed, 0 failed, 0 skipped, log `evidence_t4/pdc_x_d3_with_extras.txt`. Earlier texts that state 16 nodes or "48 passed, 4 skipped" had no stored log; this measurement replaces them.

## 3. `prod_q` ext4 probe node, cause ENV (asserts a non-Linux host)

- `tests/qualification/prod_q/test_prod_q_r1_r7_q_od_r2_03_single_node_production_profile_v1_gate.py::test_od_r2_03_profile_02_ext4_probe_not_target_verified_off_linux`

The test asserts `probe.applicable is False`. `probe_linux_ext4_mount_for_path` (`intergrax/applications/_shared/single_node_production_profile_v1.py`) returns that only when `sys.platform != "linux"`,
so the node is red on Linux by construction. On Windows: 1 passed, log `evidence_t4/prod_q_ext4_probe_windows.txt`.

## 4. ECS-S3-09 repaired gate-file record

`tests/qualification/enterprise_campaign/s3_09` (the repaired record is checked by `test_ecs_s3_09_a5_006_gate_files.py`): 60 passed on Windows, log `evidence_t4/ecs_s3_09_windows.txt`.

## 5. COMPAT-X (KR-15) and prod_q d7

- The 17 `compat_x` nodes repaired by `615d34a1c8` (PR #2350) are green: CI run 51979871987 at `db4ad6f205` (`compat_x` 435 passed).
- The `prod_q` d7 test race (class TEST-DEFECT, repaired by PR #2350 in `test_prod_q_p0_integrity.py`) is green: CI runs 51976531213, 51977926968 and 51979871987.

## 6. Rows with no node ids

KR-12 (`dist_scale_x`) keeps no node ids: the sources give a count of 3 and name no nodes, so none are invented.
