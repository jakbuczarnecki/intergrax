# AFS-W3-22 known-red disposition

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W3-22).
Measured at development `c44eadcab0401f22207a04e03b84702f0bd71a24` (after #1419). Source register: open PR #1414
(`known_red_register.v1.json`). This note is the proposed register diff once #1414 lands; it edits no register file.
Targeted files only; no broad runs. "Measured" means run by the AFS-W3-22 implementer on this SHA.

Classes: FIXED (green, with the fixing commit), ENV (environment cause), REQUAL (needs requalification, not a
product defect).

## Rows measured here

| Row | Class | Evidence (node ids, counts, SHA) | Proposed register change |
|---|---|---|---|
| KR-08 | FIXED (already) | The 15 registered nodes: `test_evol_x_real_repo_fresh_clone.py` 15 passed (with `--basetemp=D:/t`); `test_iiac_activation_gate.py` and `test_iiac_negative_guards.py` all passed (first run: 54 passed, 1 skipped, 15 errors; the 15 errors were `git checkout` "Filename too long" on this worktree's path depth, Windows MAX_PATH, not a product failure) @ c44eadcab. ACT-N11 is red only on a PR that changes a product path (train-only). | status FIXED; red_class FIXED; evidence_delta = this run. Note: the fresh-clone nodes need a short checkout path or `--basetemp` (same family as KR-25). |
| KR-13 | FIXED (already) | `tests/unit/platform_proofs/scenarios/ai_incident_investigation`: 285 passed, 9 skipped, 0 failed @ c44eadcab. Fixing commits: 79279df90 (#1354), ae162f9bf (#1374). The registered file_scope `tests/qualification/platform_domain_completeness/` does not exist; the 77 original nodes were never enumerated. | status FIXED; correct file_scope to the incident scenario directory; closure is by directory (0 failed), not by node id. |
| KR-15 | REQUAL | `tests/qualification/compat_x` (20 test files named individually; a whole-directory run is refused by the budget guard): 343 passed, 17 failed @ c44eadcab. Failing nodes: `test_compat_x_deprecation_r5_p0_gates::test_r5_p0_closed_world_gate_passes_on_current_head`; `test_compat_x_event_evolution_r3_r1_gates` x7 (`combined_gate_passes_on_current_head`, `probe_m_sanctioned_constructor_passes_classification`, `compat_current_head_inventory_reconciled`, `r3_candidate_semantic_identity_and_version_literal`, `probe_q_equal_count_substitution_fails_inventory`, `probe_r_hidden_removal_fails_inventory`, `probe_s_balanced_add_remove_fails_inventory`); `test_compat_x_pdc_x_p7_repin_delta` x7; `test_compat_x_versioning_r1_r3_identity_gates::test_cx_r1_r3_p0_inventory_reconciliation`; `test_compat_x_versioning_r1_r5_semantic_identity_reconciliation_gates::test_cx_r1_r5_closure_mechanical_inventory_and_delta`. Cause: pinned current-head inventory drift: raw_candidates 7565 vs pinned 7505, exclusions 5485 vs 5437, surfaces 1983 vs 1971, remainder fingerprint 72804e1c... vs pinned 75e5daa5.... New candidates include `wire:intergrax/runtime/adaptive/agent_design_search/sqlite_archive.py:module_level:model_dump:12` (ADAS, 78de81efa). `audit_ideal_13_1` (`test_audit_ideal_depth_gate.py`): 72 passed. `test_harness_evaluation_wiring.py`: 12 passed. Order dependence (G-24) not reproduced: every failure is deterministic. | disposition FIX stays, red_class REQUAL (not a product defect): the pins are sealed qualification evidence (EC-08 repin) and need a classified repin of about 60 new candidates plus the re-sealed fingerprint. Owner AFS-W7-07 (T-B7-CMP-REVAL). Remove `audit_ideal_13_1` and `test_harness_evaluation_wiring` from the row (green). Not repinned here: it changes sealed pins and classifications, a reserved requalification decision. |
| KR-20 | FIXED (already) | `tests/qualification/trace_x/test_trace_x_p4_r5_closed_world.py` and `test_trace_x_p4_r6_closed_world.py`: 23 passed @ c44eadcab (the three registered nodes included). Fix: 90a05d3b1 (#1378), registry anchors #1365. | status FIXED. |
| KR-07 | FIXED in source; job unproven | #1419 (c44eadcab) added `indexed_subject_refs` to the HARDEN-2A worker wrapper. The job `durable-diagnostics-external-proof` needs a MongoDB replica set; no green run exists. Not re-run here. | status FIXED-SOURCE; stays open until a green dispatch of the job is cited. |

## Rows not worked here (classification carried from the register, unchanged)

| Row | Class | Evidence | Proposed register change |
|---|---|---|---|
| KR-05 | ENV (pending proof) | Missing `INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET`; secret provisioning is Operator or repo-admin; `.tmp/proof/af-c6/result.md` @ 75128ba94, not reproduced. | red_class ENV, owner Operator (secret); no product fix. |
| KR-06 | ENV (pending proof) | OTEL collector needs a docker daemon (C10/C15 freeze); node `tests/integration/runtime/test_diag_final_external_otel_e2e.py::test_diag_final_external_otel_spine_proof`. | red_class ENV; no product fix. |
| KR-09 | REQUAL | `render_ebh7_f10_normative_matrix.py --check` prints STALE at 4c9470ddc; Operator requalification decision needed. Not run here. | keep FIX-OPEN; owner Operator decision. |
| KR-10 | REQUAL | 5 of 5 `roadmap_replay_x` nodes red at ae162f9bf (register); Operator requalification decision needed. Not run here. | keep; owner Operator decision. |
| KR-12 | ENV (pending proof) | PostgreSQL handshake and Docker (C10/C15 freeze). | red_class ENV. |
| KR-22 | ENV (pending proof) | FREEZE launcher timeout not reproduced (2.67 s); test id unverified. | red_class ENV; keep until a reproducing environment exists. |
| KR-16, KR-17, KR-18, KR-19, KR-24 | FIXED | Register already FIXED with runs at 26264b1e2 (KR-16: 7 passed, 1 skipped with extras; the others passed). Not re-run here. | none. |

Out of this item: KR-01..04, 11, 14, 21, 23, 25..28 (not W3-22 rows).
