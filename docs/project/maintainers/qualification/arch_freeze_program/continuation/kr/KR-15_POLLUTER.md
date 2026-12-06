# KR-15 - order-dependent reds: polluter hunt (T-IGX-115-M)

Result: **NOT FOUND**. The reds that reproduce today do not depend on test order.

Diagnosis only. No test, product or register file was changed. Nothing here closes KR-15.

## 1. Environment

Windows, Python 3.12, `uv sync --frozen --extra dev-ci --extra dev-ci-rag --extra rag-langchain-loaders --extra parsing-office --extra dev`.

## 2. Runs (4 of the 12 allowed)

| Run | HEAD | Command | Result |
|-----|------|---------|--------|
| 1 | branch on `3da2fec104c019ac64356009a0e2681261e20e63` | `uv run pytest tests/unit/applications/test_harness_evaluation_wiring.py -q` | 12 passed |
| 2 | started at `e75d9a98a` (see the caveat) | `uv run pytest tests/contract tests/qualification/compat_x tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py tests/unit/applications/test_harness_evaluation_wiring.py -q` | 23 failed, 451 passed |
| 3 | branch `2f7b6a2a1` | `uv run pytest tests/qualification/compat_x -q` | 23 failed, 337 passed |
| 4 | clean `origin/development` `27f6eff4c`, detached worktree | `uv run pytest tests/qualification/compat_x -q` | 23 failed, 337 passed |

Caveat for run 2: three commit steps (115-I, 115-J, 115-K) landed in the same worktree while it ran, and `compat_x` scans the tree. Runs 3 and 4 were taken at a fixed HEAD.

## 3. Findings

1. The failing node ids of runs 2, 3 and 4 are the same 23, all under `tests/qualification/compat_x/`. They fail without `tests/contract` and on clean `origin/development`.
2. The inventory counters are identical in the three runs: `raw_candidates 7489 != accepted current-head 7417`, `7488 != 7416`, `1971 != 1963`, `504 != 502`, and 3 unclassified plugin/provider candidates. This is deterministic closed-world inventory drift on `development`.
3. `test_audit_ideal_13_1_integration_marketplace` and `test_harness_evaluation_wiring.py` did not fail in the combined run.
4. No order-dependent red was reproduced, so there was no red set to bisect.

## 4. The 23 node ids

All paths are under `tests/qualification/compat_x/`, prefix `test_compat_x_`.

| File | Tests |
|------|-------|
| `event_evolution_f35_security_audit_trail_site.py` | `test_f35_production_bypass_count_and_constructor_rule_integrity_are_zero` |
| `event_evolution_r3_r1_gates.py` | `test_cx_r3_r1_` + `combined_gate_passes_on_current_head`, `reader_sites_closed_world_classified`, `constructor_sites_closed_world_evidence_backed`, `probe_m_sanctioned_constructor_passes_classification`, `constructor_evidence_rule_integrity_on_current_head`, `compat_current_head_inventory_reconciled`, `r3_candidate_semantic_identity_and_version_literal`, `probe_q_equal_count_substitution_fails_inventory`, `probe_r_hidden_removal_fails_inventory`, `probe_s_balanced_add_remove_fails_inventory` |
| `pdc_x_p7_repin_delta.py` | `test_every_added_surface_and_exclusion_is_present_and_every_removed_one_is_gone`, `test_the_legacy_projected_pin_matches_the_reconciliation_closure`, `test_the_accepted_shim_delta_is_the_previous_paths_plus_the_four_heuristic_hits`, `test_each_new_shim_path_reproduces_as_a_heuristic_hit_not_a_compatibility_shim[0]`, `test_nothing_is_unclassified_and_no_persisted_write_lacks_a_version`, `test_the_remainder_fingerprint_is_recomputed_from_the_current_inventory`, `test_the_current_head_inventory_gate_is_green_at_the_repinned_counters`, `test_a_balanced_substitution_of_an_added_candidate_fails_with_a_fingerprint_violation` |
| `plugin_provider_r4_gates.py` | `test_r4_closed_world_gate_passes_on_current_head`, `test_r4_probe_w_benign_admission_consumer` |
| `versioning_r1_r3_identity_gates.py` | `test_cx_r1_r3_p0_inventory_reconciliation` |
| `versioning_r1_r5_semantic_identity_reconciliation_gates.py` | `test_cx_r1_r5_closure_mechanical_inventory_and_delta` |

The 14 node ids named by KR-15 are not published in any tracked source, so they cannot be matched against this list.

## 5. Remaining candidate set and proposed fix

- Remaining candidates for a polluter: the files of `tests/contract`. They can be tested only after the deterministic drift is gone, because it would hide a small order-dependent count delta.
- Proposed next step (separate ticket, COMPAT-X owner): reconcile the inventory pins and classify the new candidates on `development`, then repeat run 2 at a fixed HEAD.
- Request to the ledger writer: record that the `audit_ideal_13_1` and harness-wiring reds did not reproduce, and that the `compat_x` reds are currently order-independent.
