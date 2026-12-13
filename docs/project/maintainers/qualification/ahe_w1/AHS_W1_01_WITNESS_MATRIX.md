# AHS-W1-01: W1 behavioral witness matrix

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W1-01; contract C-PROD, tests only; evidence V-PROD; H5, H9).

This record issues no qualification, certification or acceptance verdict. Acceptance of AHE-0004 stays with AHS-W1-04; W1-CERT stays with its own stage. It does not rewrite any historical record.

## Binding

- Bound SHA: the matrix was first delivered by PR #1879, merge commit `471ef7e06caf0f84bd0fa942076b796e0d6233d8` (head `cadd2f1466feb3d432b2d2f9909fa5e55c897510`, base `fd66b447c1dc546000083753293bdeb7198e43ae`). The hardening change (second PR, review findings) is based on `9a18c912b8b43d0d03ab5e18e228ff3155108909`; its head SHA is the head of that PR. Tests and this matrix only; no product code changed.
- Row text: AHE-0004 R01-R04 and AHE-0005 R01-R06 as bound in `../ahe_w0/AHS_W0_03_W1_CONTRACT_MAPPING.md`; AUD definitions from `governance/tickets/plans/PLAN_T-IGX-135-A.md`; positive and negative rows from architecture `5.30`, with the executed witnesses recorded in `W1_GAP_CLOSURE_EVIDENCE.md`.
- Node notation: `U` = `tests/unit/runtime/adaptive/agent_design_search`, `I` = `tests/integration/runtime/adaptive/agent_design_search`, written U/<file>.py::<test>. A test in `tests/unit/runtime/adaptive/agent_design_search/test_w1_witness_matrix.py` checks that every node named here exists, so a rename or deletion fails the matrix.
- No row below is satisfied by a written statement alone. Rows that AHE-0005 R04 had left as certifier arguments (C06, C10, C11, C12, P4, P8) are carried by executed nodes (section 4).

## 1. AHE-0004 and AHE-0005 rows

| Row | Witness nodes |
|---|---|
| AHE-0004 R01 baseline accounting failure | `U/test_search_controller.py::test_incomplete_baseline_accounting_blocks_candidate`; `I/test_w1_section_530_witnesses.py::test_missing_baseline_accounting_prevents_the_candidate_root` |
| AHE-0004 R02 candidate accounting failure | `I/test_minimum_adaptive_loop.py::test_incomplete_candidate_accounting_prevents_selection`; `U/test_search_controller.py::test_arm_failure_keeps_dispatched_evidence` (candidate_failed and candidate_exception cases) |
| AHE-0004 R03 search-wide observations after second-arm failure | `U/test_search_policy.py::test_failed_second_reconciliation_preserves_aggregate_observations` |
| AHE-0004 R04 fully evidenced behavior unchanged | `I/test_minimum_adaptive_loop.py::test_positive_witness_select_candidate_and_archive_restart`; `I/test_minimum_adaptive_loop.py::test_positive_witness_arm_markers_ids_reload_and_no_promotion` |
| AHE-0005 R01 cancellation after the baseline | `U/test_search_controller.py::test_cancel_after_baseline_keeps_baseline_ref_and_accounting`; `I/test_minimum_adaptive_loop.py::test_cancel_between_arms_prevents_candidate_dispatch` |
| AHE-0005 R02 candidate-stage admission rejection | `U/test_search_controller.py::test_admission_rejection_keeps_truthful_evidence` |
| AHE-0005 R03 baseline-stage admission rejection | `U/test_search_controller.py::test_baseline_admission_rejection_is_not_cancellation` |
| AHE-0005 R04 every 5.30 row has a witness | section 4 below (every row and the six former argument rows carry executed nodes), for example `I/test_minimum_adaptive_loop.py::test_positive_witness_arm_markers_ids_reload_and_no_promotion` and `I/test_w1_section_530_witnesses.py::test_archive_evidence_is_readable_and_verifiable_in_a_new_process` |
| AHE-0005 R05 delivered behavior unchanged | the AHE-0004 R01-R04 nodes above plus `U/test_search_controller.py::test_controller_positive_w1_loop` (shared with AHE-0004 R04, recorded) |
| AHE-0005 R06 arm, proposal, bridge and ledger failures | `U/test_search_controller.py::test_arm_failure_keeps_dispatched_evidence`; `U/test_search_controller.py::test_ledger_failure_cause_is_kept_in_evidence`; `U/test_w1_audit_witnesses.py::test_aud05_strategy_failure_is_explicit_non_success` |

## 2. AUD rows

| Row | Meaning (T-IGX-135-A) | Witness nodes |
|---|---|---|
| AUD-01 | cancellation never selects or seals | `U/test_w1_audit_witnesses.py::test_aud01_cancel_during_arm_never_selects_or_seals`; `U/test_w1_audit_witnesses.py::test_aud01_cancel_during_propose_with_gate_rejection_is_cancelled`; `U/test_w1_audit_witnesses.py::test_aud01_cancel_with_static_gate_rejection_is_cancelled`; `U/test_w1_audit_witnesses.py::test_aud01_cancel_during_successful_baseline_proposes_and_stores_nothing` |
| AUD-02 | dispatched baseline binding mismatch blocks dispatch | `U/test_w1_audit_witnesses.py::test_aud02_baseline_dispatch_mismatch_blocks_dispatch`; `U/test_search_controller.py::test_baseline_binding_mismatch_blocks_dispatch` |
| AUD-03 | loop runs against the canonical ledger | `U/test_w1_audit_witnesses.py::test_aud03_loop_completes_against_canonical_ledger` |
| AUD-04 | unmeasured values unknown; evidence integrity | `U/test_w1_audit_witnesses.py::test_aud04_unmeasured_values_are_unknown_and_runs_are_embedded`; `U/test_w1_audit_witnesses.py::test_aud04_sealed_references_resolve_and_tampering_is_rejected`; `U/test_w1_audit_witnesses.py::test_aud04_missing_negative_and_adversarial_coverage_blocks_selection`; `U/test_w1_audit_witnesses.py::test_aud04_foreign_dataset_dispatches_nothing` |
| AUD-05 | failures are explicit non-success | `U/test_w1_audit_witnesses.py::test_aud05_strategy_failure_is_explicit_non_success`; `U/test_w1_audit_witnesses.py::test_aud05_sealing_failure_is_explicit_non_success`; `U/test_w1_audit_witnesses.py::test_aud05_evaluation_failure_is_explicit_non_success`; `U/test_w1_audit_witnesses.py::test_aud05_snapshot_failure_is_explicit_non_success`; `U/test_w1_audit_witnesses.py::test_aud05_static_gate_failure_is_explicit_non_success` |
| AUD-06 | equal utility retains the baseline | `U/test_w1_audit_witnesses.py::test_aud06_equal_utility_retains_baseline`; `I/test_minimum_adaptive_loop.py::test_insufficient_improvement_retains_baseline_strictly` |
| AUD-07 | admission scope is authoritative | `U/test_w1_audit_witnesses.py::test_aud07_foreign_workspace_objective_dispatches_nothing`; `U/test_w1_audit_witnesses.py::test_aud07_foreign_tenant_objective_dispatches_nothing` |
| AUD-08 | type narrowing in tests (T-IGX-135-A: pyright passes on the write set) | `U/test_w1_aud08_type_witness.py::test_aud08_w1_witness_modules_have_zero_pyright_errors` (the W1 test modules are pyright-clean); `U/test_w1_aud08_type_witness.py::test_aud08_product_write_set_does_not_exceed_recorded_baseline`. Open residual: the product write set (`agent_design_search/` and `evaluation_contracts.py`) still has 11 pyright errors, so "pyright passes on the write set" is not met for product modules. They are baselined by file and rule (promotion_bridge, candidate_selection, search_controller, evaluation_contracts), are typing-only, were left unfixed to avoid product-path edits, and the baseline may shrink but must not grow. |
| AUD-09 | CI and enterprise audit on one certification SHA | not a behavioral row. Out of AHS-W1-01 scope (legacy refs name AUD-01..07, AUD-08, AUD-10); carried by AHS-W1-02 and AHS-W1-03. |
| AUD-10 | deterministic digests | `U/test_w1_audit_witnesses.py::test_aud10_sealed_bundle_binds_objective_and_dataset_digests`; `U/test_search_controller_gaps.py::test_selection_policy_is_sealed_and_bound_by_the_digest` |

AUD-11, AUD-12 and AUD-13 are not behavioral and are not in AHS-W1-01 scope (AHS-W1-04 and `W1_GAP_CLOSURE_EVIDENCE.md`).

## 3. TR 7.1 behaviors

| Behavior | Witness nodes |
|---|---|
| cancellation | `U/test_search_controller.py::test_cancel_after_baseline_keeps_baseline_ref_and_accounting`; `I/test_minimum_adaptive_loop.py::test_cancel_between_arms_prevents_candidate_dispatch`; `U/test_w1_audit_witnesses.py::test_aud01_cancel_during_arm_never_selects_or_seals` |
| baseline accounting failure | `U/test_search_controller.py::test_incomplete_baseline_accounting_blocks_candidate` |
| candidate accounting failure | `I/test_minimum_adaptive_loop.py::test_incomplete_candidate_accounting_prevents_selection` |
| admission rejection | `U/test_search_controller.py::test_admission_rejection_keeps_truthful_evidence`; `U/test_search_controller.py::test_baseline_admission_rejection_is_not_cancellation`; `I/test_minimum_adaptive_loop.py::test_exhausted_budget_prevents_second_dispatch` |
| no sealed bundle on failure | `U/test_w1_audit_witnesses.py::test_aud01_cancel_during_arm_never_selects_or_seals`; `U/test_w1_audit_witnesses.py::test_aud05_sealing_failure_is_explicit_non_success` (both assert no sealed bundle) |
| unknown consumption never zero | `U/test_candidate_evaluator.py::test_unmeasured_tokens_stay_unknown_and_prevent_selection`; `I/test_minimum_adaptive_loop.py::test_r12_ef_missing_vs_zero_telemetry_distinction`; `U/test_search_controller_wiring.py::test_unknown_overhead_keeps_that_total_unknown` |
| scoped reads | `U/test_archive.py::test_cross_scope_rejection`; `U/test_archive.py::test_q05_04_cross_workspace_read_write_isolation`; `U/test_archive.py::test_scoped_listing_parent_child_and_sealed_bundle` |
| deterministic digests | `U/test_w1_audit_witnesses.py::test_aud10_sealed_bundle_binds_objective_and_dataset_digests`; `U/test_sqlite_archive.py::test_q15_tampered_persisted_bundle_digest_rejected`; `U/test_w1_gap_closure.py::test_gev_bundle_written_without_the_added_fields_stays_readable_with_the_same_digest` |
| import without side effects | `U/test_sqlite_archive.py::test_q16_import_side_effects_isolated` (test_sqlite_archive.py line 85); `I/test_w1_section_530_witnesses.py::test_controller_imports_no_agent_provider_or_tool_module` |

## 4. Architecture 5.30 rows

Positive row and negative rows N01-N10 follow `W1_GAP_CLOSURE_EVIDENCE.md`, one executed node per row. The positive row is run for MergeStrategy `LAST_WINS` (baseline arm) versus `CONCAT` (candidate arm).

| Row | Witness node |
|---|---|
| Positive: distinct identities, markers, SELECT_CANDIDATE, archive, no promotion | `I/test_minimum_adaptive_loop.py::test_positive_witness_arm_markers_ids_reload_and_no_promotion` |
| Positive: canonical root, multi-agent graph, arms differ only in merge strategy | `I/test_w1_section_530_witnesses.py::test_both_arms_run_the_multi_agent_graph_and_compose_under_their_own_configuration`; `U/test_search_controller.py::test_arm_requests_differ_only_in_merge_strategy` |
| Positive: independent deterministic evaluation distinguishes the arms | `I/test_w1_section_530_witnesses.py::test_archived_outputs_alone_reproduce_the_evaluation_that_distinguishes_the_arms` |
| Positive: no external effects | `I/test_w1_section_530_witnesses.py::test_positive_and_negative_loops_open_no_external_connection` |
| Positive: product profile resolver reaches the composer | `I/test_w1_section_530_witnesses.py::test_arm_configuration_composed_by_the_product_profile_resolver_reaches_the_composer` |
| N01 foreign tenant | `I/test_w1_section_530_witnesses.py::test_foreign_objective_scope_dispatches_nothing_on_the_canonical_root` (tenant_id case); `I/test_minimum_adaptive_loop.py::test_foreign_tenant_rejected_with_zero_dispatch` |
| N02 foreign workspace | `I/test_w1_section_530_witnesses.py::test_foreign_objective_scope_dispatches_nothing_on_the_canonical_root` (workspace_id case); `I/test_minimum_adaptive_loop.py::test_foreign_workspace_candidate_blocks_candidate_dispatch` |
| N03 invalid configuration | `I/test_minimum_adaptive_loop.py::test_invalid_configuration_dispatches_baseline_only` |
| N04 missing mandatory evaluation evidence | `I/test_w1_section_530_witnesses.py::test_missing_mandatory_evaluation_evidence_prevents_selection_on_the_canonical_root` |
| N05 missing resource accounting | `I/test_w1_section_530_witnesses.py::test_missing_baseline_accounting_prevents_the_candidate_root` |
| N06 exhausted budget | `I/test_minimum_adaptive_loop.py::test_exhausted_budget_prevents_second_dispatch`; `U/test_search_controller.py::test_token_budget_refusal_prevents_any_additional_dispatch` (controller level: one dispatch, no candidate, no seal) |
| N07 cancellation | `I/test_minimum_adaptive_loop.py::test_cancel_between_arms_prevents_candidate_dispatch` |
| N08 ABSTAIN | `I/test_minimum_adaptive_loop.py::test_abstain_unacceptable_baseline_and_candidate` |
| N09 RETAIN_BASELINE | `I/test_minimum_adaptive_loop.py::test_insufficient_improvement_retains_baseline_strictly` |
| N10 archive survives restart | `I/test_w1_section_530_witnesses.py::test_archive_evidence_is_readable_and_verifiable_in_a_new_process` |
| 5.29 controller imports no agent, provider or tool module | `I/test_w1_section_530_witnesses.py::test_controller_imports_no_agent_provider_or_tool_module` |

### Former AHE-0005 R04 argument rows (AHE-0005 REPORT numbering)

| Row | Condition | Witness node |
|---|---|---|
| C06 | same dataset and evaluators | `I/test_w1_section_530_witnesses.py::test_both_arms_run_the_multi_agent_graph_and_compose_under_their_own_configuration`; `U/test_search_controller.py::test_arm_requests_differ_only_in_merge_strategy` |
| C10 | canonical LAB root with bounded multi-agent graph | `I/test_w1_section_530_witnesses.py::test_both_arms_run_the_multi_agent_graph_and_compose_under_their_own_configuration` |
| C11 | FinalResponseComposer consumes the effective configuration | `I/test_w1_section_530_witnesses.py::test_arm_configuration_composed_by_the_product_profile_resolver_reaches_the_composer` |
| C12 | real composition path, no mocked final answers | `I/test_minimum_adaptive_loop.py::test_both_arms_use_same_registry_and_authority`; `I/test_w1_section_530_witnesses.py::test_both_arms_run_the_multi_agent_graph_and_compose_under_their_own_configuration` |
| P4 | independent deterministic evaluation distinguishes the arms | `I/test_w1_section_530_witnesses.py::test_archived_outputs_alone_reproduce_the_evaluation_that_distinguishes_the_arms` |
| P8 | no real external effects | `I/test_w1_section_530_witnesses.py::test_positive_and_negative_loops_open_no_external_connection` |

## 5. Result at one SHA

Run result recorded in the PR description (command, counts, head SHA). A defect exposed by a witness would be fixed red-first in ADAS; none was exposed. The one change to existing test code is a typing-only fix in `I/test_w1_section_530_witnesses.py` (three pyright diagnostics), required for the AUD-08 witness.
