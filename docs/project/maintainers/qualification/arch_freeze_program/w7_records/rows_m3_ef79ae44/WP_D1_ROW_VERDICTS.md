# WP-D1 row verdicts at the pinned M3

Package WP-D1: FRZ-EXE (7), FRZ-GOV (10), FRZ-REC (10) = 27 rows. Items AFS-W7-05-P283 and AFS-W7-02 / AFS-W7-05.
Independent row auditor; I wrote none of the audited code, tests, documents or evidence. This file changes no row
status.

## Binding

- M3 = IMPLEMENTATION_SHA = FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA = `ef79ae447d20f71099aea0a045c25c93f777cbe8`
  (register row OD-AF-78; record `arch_freeze_program/AFS_W6_11_M3_PIN_T3_RECORD.md`; pinned by the delegate, not
  ratified by the Operator). Final G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`.
- Read at `development` `524805e7c0f8df4f66d515de73d9ec1445b6384f`.
  `git diff --name-only ef79ae447d 524805e7c0 -- . ':!docs'` is empty (0 paths).

## Evidence runs

| Tag | Run | Tested commit | What it shows |
|---|---|---|---|
| L | own targeted run of 31 row test files, one pytest process, local Windows environment, `uv run --extra dev-ci --extra dev-unit-cert pytest <files> -q -rsf -p no:randomly` | code of M3 (checkout `524805e7c0`) | 782 passed, 5 skipped (Redis unavailable, state_x R3-R2 support), 0 failed, 0 errors. Every node cited with tag L was found by name in the JUnit: passed, not skipped. JUnit sha256 `aded7c9d97fcecae1bd1cc401f4542b1fce26ff88f18bec86b41ed2020ba726f` (kept outside the repository). |
| F | `ci full` run 51918289595, jobs `gate-tests-shard` (success) | `b7606d2721` | unit nodes marked `gate` under `tests/unit`. No JUnit by name exists; a node rests on the job result, the module `gate` marker and the shard targets in `.github/workflows/unit-tests.yml`. |

Carry-forward proof G1 (for every node tagged F):
`git diff --stat b7606d2721 ef79ae447d -- intergrax agents applications scripts .github pyproject.toml uv.lock tests testing_support`
lists one file, `tests/qualification/ebh_7/_constants.py` (a count and a comment). No file under `tests/unit` uses it
(recorded in `AFS_W4_04_FCS_T3_RECORD.md`, section (c)). Product, dependency, workflow and unit test inputs of these
nodes are identical. Nodes tagged L need no carry-forward.

## Rows

| Row | Verdict | Class | Evidence at M3 (node (file alias, run)) | Carry-forward proof | Closing action |
|---|---|---|---|---|---|
| FRZ-EXE-01 | PASS | - | `test_launcher_deny_skips_intake` (LAUNCH, L); `test_scenario_a_root_admission_allow_single_intake` (E2EA, L); `test_scenario_b_root_admission_deny_zero_intake` (E2EA, L); `test_denying_adapter_returns_runtime_deny` (ADM, L); `test_unavailable_adapter_fail_closed` (ADM, L); `test_evaluator_unconfigured_fail_closed` (ADM, L); `test_failure_injection_unconfigured_root_admission_denies` (E2EF, L); `test_failure_injection_unavailable_admission_port_denies` (E2EF, L); `test_execution_runtime_mints_root_background_child_and_retry_identity` (IDG, F); `test_no_identity_mint_outside_execution_runtime` (IDG, F); `test_no_identity_bind_outside_execution_boundary` (IDG, F); `test_ebh_4_r1_nexus_loop_construction_outside_ee_is_zero` (EBH4, F) | G1 for F nodes; L run on M3 code | none |
| FRZ-EXE-02 | PASS | - | `test_scenario_a_root_admission_allow_single_intake` (E2EA, L); `test_scenario_b_root_admission_deny_zero_intake` (E2EA, L); `test_launcher_deny_skips_intake` (LAUNCH, L); `test_mp4r7_success_e2e` (MP, L); `test_ebh_4_r1_production_nexus_imports_outside_ee_are_zero` (EBH4, F); `test_ebh_4_r1_nexus_loop_construction_outside_ee_is_zero` (EBH4, F); `test_ebh_4_r1_worker_no_reference_allowing_admission` (EBH4, F); `test_child_admission_unavailable_blocks_delegate_and_marks_degraded` (LIN, L) | G1 for F nodes; L run on M3 code | none |
| FRZ-EXE-03 | PASS | - | `test_ebh_4_r1_application_nexus_factory_removed` (EBH4, F); `test_ebh_4_r1_runtime_task_does_not_import_nexus_loop` (EBH4, F); `test_ebh_4_r1_production_nexus_imports_outside_ee_are_zero` (EBH4, F); `test_ebh_4_r1_scenario_runtime_public_surface_has_no_orchestration_materialization` (EBH4, F); `test_ebh_4_r1_nexus_loop_construction_outside_ee_is_zero` (EBH4, F); `test_ebh_4_r1_neutral_contracts_do_not_import_nexus` (EBH4, F); `test_ebh_4_r1_worker_no_reference_allowing_admission` (EBH4, F); `test_agent_contract_import_purity` (EBH2B, F); `test_uaep_protocol_import_purity` (EBH2B, F) | G1 | none |
| FRZ-EXE-04 | PASS | - | `test_agent_contract_import_purity` (EBH2B, F); `test_uaep_protocol_import_purity` (EBH2B, F); `test_agent_contract_run_uses_canonical_io` (EBH2B, F); `test_third_party_plugin_agent_run` (EBH2B, F); `test_uaep_agent_get_steps_signature_purity` (EBH2B, F); `test_minimal_uaep_plugin_protocol` (EBH2B, F); `test_scenario_a_root_admission_allow_single_intake` (E2EA, L) | G1 for F nodes; L run on M3 code | none |
| FRZ-EXE-05 | PASS | - | `test_child_admission_unavailable_blocks_delegate_and_marks_degraded` (LIN, L); `test_child_narrows_parent_authority` (AUTH, F); `test_delegated_child_exposes_effective_delegation_evidence` (AUTH, F); `test_nested_child_cannot_expand_beyond_immediate_parent` (AUTH, F); `test_child_restores_parent_authority_after_success` (AUTH, F); `test_child_runner_fails_without_active_authority` (AUTH, F); `test_ee_b3_a_parent_read_scope_child_write_scope_denied` (EEA, F); `test_ee_b3_c_child_write_beyond_parent_read_denied` (EEC, F) | G1 for F nodes; L run on M3 code | none |
| FRZ-EXE-06 | PASS | - | `test_execution_runtime_mints_root_background_child_and_retry_identity` (IDG, F); `test_no_identity_mint_outside_execution_runtime` (IDG, F); `test_no_identity_bind_outside_execution_boundary` (IDG, F); `test_nexus_scanned_tree_has_no_identity_mint_or_bind` (IDG, F); `test_background_persistence_does_not_mint_identity` (IDG, F); `test_runtime_authority_module_mints_execution_id_only_in_runtime_authority_functions` (IDG, F); `test_metadata_cannot_set_runtime_owned_state` (INV27, L); `test_task_naming_another_identity_is_refused_before_a_run_exists` (RUNS, L); `test_caller_supplied_workspace_is_refused_before_a_run_exists` (RUNS, L); `test_bridge_refuses_a_task_naming_another_identity` (RUNS, L); `test_bridge_accepts_a_task_naming_the_authoritative_identity` (RUNS, L); `test_same_request_id_gives_two_independent_pauses` (SCOPE, F); `test_pause_stored_under_the_old_id_is_refused_for_a_foreign_task_or_tenant` (SCOPE, F) | G1 for F nodes; L run on M3 code | none |
| FRZ-EXE-07 | PASS | - | `test_ee_b1_3_no_forbidden_worker_plane_symbols_in_concurrent_work` (WRK, F); `test_ee_b1_3_concurrent_work_no_identity_mint` (WRK, F); `test_ee_b1_3_canonical_owner_named_in_model` (WRK, F); `test_sched_q14_scheduling_core_import_layer_gate` (SCHED, L); `test_sched_q15_no_alternate_execution_engine_in_scheduler_core` (SCHED, L); `test_sched_q6_stale_fence_cannot_complete_a_reclaimed_schedule` (SCHED, L); `test_sched_restart_after_failed_dispatch_does_not_execute_twice` (SCHED, L); `test_sched_scheduler_without_notifier_never_executes` (SCHED, L); `test_sched_host_wiring_product_without_binding_fails_at_composition` (SCHED, L); `test_background_persistence_does_not_mint_identity` (IDG, F) | G1 for F nodes; L run on M3 code | none |
| FRZ-GOV-01 | PASS | - | `test_scenario_b_root_admission_deny_zero_intake` (E2EA, L); `test_gr11_g19_decision_requirement_not_execution_authority` (GR11, L); `test_launcher_deny_skips_intake` (LAUNCH, L) | none needed: run on M3 code | none |
| FRZ-GOV-02 | PASS | - | `test_direct_boundary_required_without_material_denies_no_effect` (GR6, F); `test_scenario_l_stale_proposal_fail_closed` (E2ED, L); `test_mp4r7_human_approve_governance_deny_prevents_continuation_and_operation` (MP, L); `test_mp4r7_stale_current_policy_blocks_execution_after_human_approval` (MP, L); `test_mp4r7_stale_proposal_fail_closed` (MP, L) | G1 for F nodes; L run on M3 code | none |
| FRZ-GOV-03 | PASS | - | `test_child_narrows_parent_authority` (AUTH, F); `test_nested_child_cannot_expand_beyond_immediate_parent` (AUTH, F); `test_child_inherits_parent_authority_when_no_scopes_requested` (AUTH, F); `test_default_policy_narrows_parent_authority` (CHPOL, F); `test_default_policy_nested_child_overreach_denied` (CHPOL, F); `test_ee_b3_a_parent_read_scope_child_write_scope_denied` (EEA, F); `test_ee_b3_c_child_write_beyond_parent_read_denied` (EEC, F) | G1 | none |
| FRZ-GOV-04 | PASS | - | `test_child_narrows_parent_authority` (AUTH, F); `test_delegated_child_exposes_effective_delegation_evidence` (AUTH, F); `test_child_restores_parent_authority_after_success` (AUTH, F); `test_default_policy_narrows_parent_authority` (CHPOL, F); `test_ee_b3_c_child_write_beyond_parent_read_denied` (EEC, F); `test_metadata_cannot_set_runtime_owned_state` (INV27, L); `test_lab_intake_route_refuses_forged_state` (INV27, L); `test_runs_route_refuses_a_forged_serialized_task` (INV27, L) | G1 for F nodes; L run on M3 code | none |
| FRZ-GOV-05 | PASS | - | `test_coordinator_with_valid_material_and_governance_allow` (GR6, F); `test_mp4r7_stale_current_policy_blocks_execution_after_human_approval` (MP, L); `test_mp4r7_stale_proposal_fail_closed` (MP, L); `test_c11_fresh_deny_over_grant_blocks_provider` (PGC, F); `test_host_without_trigger_refuses_a_late_approval` (ROUTES, L). DF-077 (resume half) is an accepted residual under OD-AF-52; it bounds the row, it does not replace a node. | G1 for F nodes; L run on M3 code | none |
| FRZ-GOV-06 | PASS | - | `test_deny_and_require_human_execute_zero_effects` (GR3, F); `test_mp4r7_human_approve_governance_deny_prevents_continuation_and_operation` (MP, L); `test_mp4r7_human_reject_e2e` (MP, L); `test_reject_and_escalate_verdicts_are_recorded_through_materialization` (FC1H, L); `test_strict_loop_refuses_missing_human_decision_store` (FC1L, L); `test_strict_loop_refuses_in_memory_human_store` (FC1L, L); `test_late_approval_is_refused_and_the_timeout_policy_still_applies` (LATE, F); `test_answers_after_expiry_follow_the_configured_policy` (LATE, F); `test_timed_request_without_a_deadline_is_not_approvable` (LATE, F); `test_late_approval_is_a_conflict_that_announces_nothing` (ROUTES, L); `test_answer_without_the_pausing_authority_leaves_the_task_answerable` (ROUTES, L); `test_answer_the_authority_cannot_resolve_announces_no_resume` (ROUTES, L); `test_concurrent_double_answers_have_one_winner` (ROUTES, L); `test_refused_answer_changes_neither_continuation_nor_checkpoint` (SURF, L); `test_principal_of_another_tenant_cannot_answer_the_task` (SURF, L); `test_second_answer_while_the_first_is_in_flight_is_refused` (SURF, L); `test_another_verdict_after_a_fault_is_refused` (REENT, L); `test_another_approver_after_a_fault_is_refused` (REENT, L); `test_repeat_after_the_deadline_is_refused` (REENT, L); `test_unresolved_answer_does_not_mark_request_approved` (INV27, L); `test_resolution_of_an_earlier_gate_does_not_approve_a_waiting_one` (INV27, L); `test_core_loop_never_completes_gated_action_on_fresh_run` (INV27, L); `test_genuine_approval_resumes_from_a_reloaded_checkpoint` (INV27, L); `test_lab_intake_route_never_delivers_without_an_answer` (INV27, L); `test_authenticated_run_route_never_delivers_without_an_answer` (INV27, L). DF-223 and DF-224 (two shipped builds set the explicit human-decision persistence waiver) are no approval path: the waiver is refused together with a HITL bundle. DF-222 (hosts that pass neither a store nor the waiver) fails closed: strict runtime refuses to start. | G1 for F nodes; L run on M3 code | none |
| FRZ-GOV-07 | PASS | - | `test_direct_boundary_required_without_material_denies_no_effect` (GR6, F); `test_gr10_r6_r1_governed_builder_requires_evidence_persistence` (GR10S, L); `test_scenario_evidence_failure_does_not_create_allow_or_success` (E2EV, L); `test_strict_worker_composition_refuses_missing_persistence` (FC1H, L); `test_strict_loop_refuses_in_memory_human_store` (FC1L, L); `test_mp4r7_evidence_failure_preserves_primary` (MP, L) | G1 for F nodes; L run on M3 code | none |
| FRZ-GOV-08 | PASS | - | `test_policy_provenance_fields_and_order` (PROV, L); `test_policy_cross_tenant_rejected` (PROV, L); `test_policy_malformed_payload_fails_closed` (PROV, L); `test_profile_missing_binding_fails_when_reader_configured` (PROV, L); `test_policy_provenance_from_canonical_governance_persistence_chain` (PROV, L); `test_child_profile_inheritance_pins_child_to_parent_revision` (PROV, L); `test_child_profile_inheritance_missing_parent_binding_fails_before_delegate` (PROV, L); `test_child_profile_inheritance_cross_tenant_parent_invisible` (PROV, L); `test_host_task_restore_missing_binding_fails_closed` (HREV, L); `test_resume_implicit_reentry_missing_binding_fails_closed` (HREV, L) | none needed: run on M3 code | none |
| FRZ-GOV-09 | PASS | - | `test_gr11_g19_decision_requirement_not_execution_authority` (GR11, L); `test_gr11_g21_dynamic_registration_classified_and_composition_time_evidence` (GR11, L); `test_scenario_plugin_custom_runtime_execution_policy_admission_via_composition_launcher` (E2EP, L); `test_ee_b3_a_parent_read_scope_child_write_scope_denied` (EEA, F); `test_unavailable_adapter_fail_closed` (ADM, L); `test_evaluator_unconfigured_fail_closed` (ADM, L) | G1 for F nodes; L run on M3 code | none |
| FRZ-GOV-10 | PASS | - | `test_ad2_activation_deny_zero_commits` (CPG, F); `test_ad3_activation_require_human_zero_commits_preserves_scope` (CPG, F); `test_ad5_rollback_deny_zero_commits` (CPG, F); `test_ad6_rollback_require_human_zero_commits` (CPG, F); `test_ad8_stale_state_cas_rejects_after_allow` (CPG, F); `test_ads2_install_deny_zero_mutations` (DSR, F); `test_ads3_install_require_human_zero_mutations_preserves_scope` (DSR, F); `test_ads20_policy_failure_deny_zero_mutation` (DSR, F); `test_ads21_modify_deny_zero_mutation` (DSR, F) | G1 | none |
| FRZ-REC-01 | PASS | - | `test_r3_r2_q30_expired_running_uncertain_not_reclaimable_queue` (R32, L); `test_r3_r2_q32_crash_window_canonical_production_path_no_duplicate_effect` (R32, L); `test_stop_mid_message_does_not_commit_and_redelivery_runs_it_again` (KAF, L); `test_infrastructure_fault_stops_without_committing_past_the_message` (KAF, L); `test_events_topic_down_after_success_never_runs_the_effect_again` (KAF, L); `test_ledger_completion_outage_never_runs_the_effect_twice` (KAF, L); `test_winner_dies_in_handler_with_retry_budget_is_not_rerun` (OWN, L); `test_redelivery_after_death_between_ledger_claim_and_row_write_resumes` (OWN, L) | none needed: run on M3 code | none |
| FRZ-REC-02 | PASS | - | `test_r4_r1_worker_recovery_invalid_checkpoint_fail_closed` (R41, L); `test_r4_r1_worker_recovery_cross_tenant_checkpoint_denied` (R41, L); `test_sched_q3_tenant_mismatch_blocks_resume` (SCHED, L); `test_same_request_id_with_a_durable_store_after_restart` (SCOPE, F); `test_same_answer_after_a_fault_finishes_the_task_once` (REENT, L) | G1 for F nodes; L run on M3 code | none |
| FRZ-REC-03 | PASS | - | `test_r6_q05_resume_preserves_logical_run_identity` (R6, L); `test_r4_r1_q1_worker_recovery_positive_runtime_reconciles_identity` (R41, L); `test_same_answer_after_a_fault_finishes_the_task_once` (REENT, L); `test_run_past_its_claim_is_not_repeated` (REENT, L); `test_same_request_id_with_a_durable_store_after_restart` (SCOPE, F); `test_pause_stored_under_the_old_id_is_answered_by_its_own_task` (SCOPE, F) | G1 for F nodes; L run on M3 code | none |
| FRZ-REC-04 | PASS | - | `test_r6_q18_inspection_replay_is_read_only` (R6, L); `test_r3_r2_q23_retryable_redelivery_canonical_idempotency_replay` (R32, L); `test_redelivery_of_a_terminal_status_does_not_run` (KAF, L); `test_failed_write_after_the_effect_is_completed_through_the_ledger` (KAF, L); `test_two_identical_repeats_run_the_effect_once` (REENT, L); `test_answer_to_an_answered_task_is_refused_without_a_trace` (ROUTES, L) | none needed: run on M3 code | none |
| FRZ-REC-05 | PASS | - | `test_r6_q03_no_first_class_fork_contract` (R6, L); `test_r6_q38_frz_rec_05_completeness_gate_pass` (R6, L) | none needed: run on M3 code | none |
| FRZ-REC-06 | PASS | - | `test_r3_r2_q32_crash_window_canonical_production_path_no_duplicate_effect` (R32, L); `test_r5_q1_old_checkpoint_newer_terminal_restore_skew_fails_closed` (R5Q1, L); `test_infrastructure_fault_stops_without_committing_past_the_message` (KAF, L); `test_undecodable_attempt_record_is_recorded_failed_and_committed` (KAF, L); `test_late_first_writer_does_not_reopen_a_task_already_claimed` (IDEM, L) | none needed: run on M3 code | none |
| FRZ-REC-07 | PASS | - | `test_r3_r2_q30_expired_running_uncertain_not_reclaimable_queue` (R32, L); `test_uncertain_ledger_outcome_is_recorded_failed_and_committed` (KAF, L); `test_failed_row_reread_leaves_the_ledger_claim_to_its_lease` (OWN, L) | none needed: run on M3 code | none |
| FRZ-REC-08 | PASS | - | `test_r5_q38_frz_rec_08_completeness_gate` (R5, L); `test_r5_q1_old_compensation_queue_newer_idempotency_no_duplicate_effect` (R5Q1, L) | none needed: run on M3 code | none |
| FRZ-REC-09 | PASS | - | `test_r5_q1_old_checkpoint_newer_terminal_restore_skew_fails_closed` (R5Q1, L); `test_r4_r1_worker_recovery_cross_tenant_checkpoint_denied` (R41, L); `test_r4_r1_q1_worker_recovery_positive_runtime_reconciles_identity` (R41, L); `test_pause_stored_under_the_old_id_is_refused_for_a_foreign_task_or_tenant` (SCOPE, F); `test_principal_of_another_tenant_cannot_answer_the_task` (SURF, L); `test_only_the_owner_tenant_reads_or_cancels_a_run` (RUNS, L) | G1 for F nodes; L run on M3 code | none |
| FRZ-REC-10 | PASS | - | `test_r3_r3_q13_corrupt_approver_provenance_fail_closed` (R33, L); `test_r4_q05_empty_task_snapshot_rejected` (R4, L); `test_r5_q1_terminal_backend_corruption_is_not_treated_as_absence` (R5Q1, L); `test_undecodable_attempt_record_is_recorded_failed_and_committed` (KAF, L); `test_corrupt_authority_record_is_recorded_failed_and_committed` (KAF, L) | none needed: run on M3 code | none |

## Counters

| Family | PASS | EXCLUDED | RESIDUAL | FAIL | NOT DETERMINABLE | rows |
|---|---|---|---|---|---|---|
| EXE | 7 | 0 | 0 | 0 | 0 | 7 |
| GOV | 10 | 0 | 0 | 0 | 0 | 10 |
| REC | 10 | 0 | 0 | 0 | 0 | 10 |
| total | 27 | 0 | 0 | 0 | 0 | 27 |

## File aliases

| Alias | File | Run |
|---|---|---|
| ADM | `tests/unit/runtime/governance/test_runtime_execution_policy_admission.py` | L |
| AUTH | `tests/unit/runtime/execution/test_active_execution_authority.py` | F |
| CHPOL | `tests/unit/runtime/execution/authority/test_child_execution_authority_policy.py` | F |
| CPG | `tests/unit/agent_distribution/test_agent_distribution_control_plane_governance.py` | F |
| DSR | `tests/unit/agent_distribution/test_agent_distribution_desired_state_remediation.py` | F |
| E2EA | `tests/qualification/governance/test_governance_e2e_authorization.py` | L |
| E2ED | `tests/qualification/governance/test_governance_e2e_decision.py` | L |
| E2EF | `tests/qualification/governance/test_governance_e2e_fail_closed.py` | L |
| E2EP | `tests/qualification/governance/test_governance_e2e_pluginability.py` | L |
| E2EV | `tests/qualification/governance/test_governance_e2e_evidence_diagnostics.py` | L |
| EBH2B | `tests/unit/architecture/test_ebh_2b_agent_nexus_contract_separation.py` | F |
| EBH4 | `tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py` | F |
| EEA | `tests/unit/runtime/architecture/test_ee_b3_a_authority_escalation_gate.py` | F |
| EEC | `tests/unit/runtime/architecture/test_ee_b3_c_child_authority_escalation_abuse.py` | F |
| FC1H | `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py` | L |
| FC1L | `tests/unit/runtime/nexus/test_fc1_nexus_loop_persistence_posture.py` | L |
| GR10S | `tests/qualification/governance/strategy/test_gr10_r6_r1_inference_evidence_composition_qualification.py` | L |
| GR11 | `tests/qualification/governance/gr11/test_gr11_plugin_enterprise_certification.py` | L |
| GR3 | `tests/unit/runtime/governance/test_gr3_canonical_inner_enforcement.py` | F |
| GR6 | `tests/unit/runtime/policy/test_gr6_r1_decision_requirement_enforcement.py` | F |
| HREV | `tests/unit/runtime/execution/test_host_task_revision_reentry.py` | L |
| IDEM | `tests/unit/queueing/test_afs_w7_10_idempotency_claim.py` | L |
| IDG | `tests/unit/runtime/architecture/test_execution_identity_single_authority_gate.py` | F |
| INV27 | `tests/unit/runtime/human/test_inv27_untrusted_intake_runtime_state.py` | L |
| KAF | `tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py` | L |
| LATE | `tests/unit/runtime/human/test_afs_w7_05_late_approval.py` | F |
| LAUNCH | `tests/unit/runtime/governance/test_gr2_r3_root_execution_launcher.py` | L |
| LIN | `tests/unit/runtime/execution/lineage/test_child_lineage_admission_failure.py` | L |
| MP | `tests/unit/mp4r7/test_enterprise_integration_qualification.py` | L |
| OWN | `tests/unit/queueing/test_afs_w7_05_equal_owner_claim.py` | L |
| PGC | `tests/unit/agents/external_contractor_adapter/test_pg_fix_c_scoped_approval_grant.py` | F |
| PROV | `tests/unit/runtime/observability/reconstruction/test_p5_r1_policy_profile_provenance.py` | L |
| R32 | `tests/qualification/state_x/_r3_r2_qualification_tests.py` | L |
| R33 | `tests/qualification/state_x/_r3_r3_qualification_tests.py` | L |
| R4 | `tests/qualification/state_x/_r4_task_checkpoint_restore_qualification_tests.py` | L |
| R41 | `tests/qualification/state_x/_r4_r1_restore_consumer_convergence_tests.py` | L |
| R5 | `tests/qualification/state_x/_r5_backup_restore_qualification_tests.py` | L |
| R5Q1 | `tests/qualification/state_x/_r5_q1_cross_store_restore_tests.py` | L |
| R6 | `tests/qualification/state_x/_r6_recovery_branching_qualification_tests.py` | L |
| REENT | `tests/unit/runtime/human/test_afs_w7_05_claim_reentry.py` | L |
| ROUTES | `tests/unit/runtime/human/test_afs_w7_05_late_approval_routes.py` | L |
| RUNS | `tests/unit/api/fastapi_core/runs/test_runs_tenant_binding.py` | L |
| SCHED | `tests/qualification/sched_01/test_sched_01_gates.py` | L |
| SCOPE | `tests/unit/runtime/human/test_afs_w7_05_pause_continuation_scope.py` | F |
| SURF | `tests/unit/runtime/human/test_afs_w7_05_human_answer_surfaces.py` | L |
| WRK | `tests/unit/runtime/architecture/test_ee_b1_3_worker_architecture_gate.py` | F |

## Source delta since my earlier audit (`9d91c8120c..ef79ae447d`), read against the rows

The verdicts rest on the runs above, not on the earlier results. This reading says what the new source changes mean for
the rows.

- Human and continuation code (`runtime/human`, `execution/continuation`, `long_running`): import moves and removal of
  compatibility names (GOV-06, REC-02, REC-03, REC-09). `intergrax/queueing`, `runtime/background_execution` and
  `runtime/governance` did not change.
- Plugin admission: authority and budget policy registries, tool selection and tool invocation pattern loaders now
  require provenance admission before an entry point is loaded (EXE-01, EXE-05, GOV-03, GOV-04, GOV-09). Narrowing.
- Capacity control plane: types, mutation types and revision tokens renamed (GOV-02, GOV-10). Request, authorization
  and apply remain separate steps.
- External operation redrive: the trusted effect bindings moved from contracts to runtime (REC-07).
- `runtime/nexus` tool and agent files: removed compatibility re-exports and aliases; `agents/authoring/step_loop.py`
  removed a deprecated alias (EXE-03, EXE-04).
- The freeze checklist and the STATE-X R5 and R6 certification documents did not change (REC-05, REC-08).

## Records owed (no verdict depends on them)

1. The checklist cells of these rows cite runs at earlier SHAs (for example FRZ-REC-09 at `026479a8`); the promotion
   record should cite this file and the runs above. A rating of a row in the checklist is not made here.

## Limits

- Nodes tagged F were not seen by test case name.
- Skipped cases in run L are not relied on; live external services (Redis and others) are not covered by any node here.
- The source delta was read selectively (the areas listed above), not line by line over all changed product files.
- HARNESS, CTRL-X and SKILL-X citations in checklist cells were not re-verified.
- The `igx_goal test-claim` answered `run`; a result record from a sub-agent session may be refused by the goal lease.

## Owed by the Operator

Nothing for a row of this package. The pin itself (M3, the reading of "product tree = G2") is a delegate act not
ratified by the Operator, as the pin record states; these verdicts are bound to that pin.

## Findings for the deferred register

None new.
