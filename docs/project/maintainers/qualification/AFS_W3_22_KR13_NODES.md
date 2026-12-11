# AFS-W3-22 KR-13 node enumeration

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W3-22).

Command (same selection at each SHA, run once per SHA from a `git archive` copy of that tree, `--basetemp=D:/t/<name>`):
`pytest tests/unit/platform_proofs/scenarios/ai_incident_investigation tests/unit/applications/test_scenario_runtime_baseline.py -q`

| SHA | Meaning | Result |
|---|---|---|
| `d39a520dd` | the registered baseline | 78 failed, 230 passed, 9 skipped: the 77 nodes below plus `tests/unit/applications/test_scenario_runtime_baseline.py::test_execute_scenario_task_persists_finalized_trace_for_orchestration` (a file added to the run because #1354 changed it; not part of the registered 77) |
| `f310354df` | parent of #1354 (`79279df90`), the pre-fix prefix | 75 failed, 235 passed, 9 skipped: the 77 nodes minus the two `test_architecture_scaffold_gate.py` nodes (already fixed before the prefix) |
| `8b6531c79` | development after #1495 (HEAD of this branch) | the 75 prefix-red nodes: 75 passed (181.9 s); the 2 scaffold nodes plus the baseline node: 3 passed. The whole directory was last run whole at `c44eadcab`: 285 passed, 9 skipped, 0 failed |

Result: the registered 77 reds are reproduced exactly at `d39a520dd`. 75 are RED at the pre-fix prefix and GREEN at HEAD (fixed by #1354 `79279df90` and #1374 `ae162f9bf`). The 2 `test_architecture_scaffold_gate.py` nodes are RED only at `d39a520dd` and already GREEN at the prefix and at HEAD, so a commit between `d39a520dd` and `f310354df` fixed them (not individually attributed).

## The 77 nodes (paths relative to `tests/unit/platform_proofs/scenarios/ai_incident_investigation/`)

- `test_architecture_scaffold_gate.py::test_platform_execution_persists_terminal_runtime_event`
- `test_architecture_scaffold_gate.py::test_tenant_invariant_standalone`
- `test_autonomous_evidence_gathering.py::test_alternative_tool_order_executes_planner_selected_sequence`
- `test_autonomous_evidence_gathering.py::test_gather_incident_evidence_delegates_to_runtime_config_tool_invoker`
- `test_autonomous_evidence_gathering.py::test_incident_scoped_invoker_preserves_decorated_canonical_invoker`
- `test_autonomous_evidence_gathering.py::test_observability_correlates_decision_trace_tool_trace_and_evidence`
- `test_autonomous_evidence_gathering.py::test_scope_rejection_does_not_invoke_canonical_tool_invoker`
- `test_baseline_evidence_gathering.py::test_baseline_does_not_duplicate_planner_gathered_staffing_schedule`
- `test_baseline_evidence_gathering.py::test_baseline_gathering_is_provider_independent`
- `test_baseline_evidence_gathering.py::test_baseline_invokes_staffing_schedule_when_planner_omits_it`
- `test_baseline_evidence_gathering.py::test_staffing_schedule_tool_failure_does_not_fabricate_evidence`
- `test_canonical_reproduction.py::test_canonical_cli_reproduces_scenario_proof`
- `test_canonical_reproduction.py::test_evidence_reproduction_command_matches_canonical_module`
- `test_completion_alignment_producer_reachable.py::test_completion_alignment_producer_reachable`
- `test_completion_alignment_producer_reachable.py::test_completion_alignment_producer_reachable_reverse_mismatch_telemetry`
- `test_diagnostic_platform_integration.py::test_application_instance_non_execution_subject_starts_investigation`
- `test_diagnostic_platform_integration.py::test_platform_attached_execution_problem_e2e`
- `test_dual_canonical_evidence.py::test_parent_runner_integration_both_canonical_evidence_valid`
- `test_dual_canonical_evidence.py::test_parent_runner_tampered_resolved_evidence_fails`
- `test_dual_canonical_evidence.py::test_parent_runner_tampered_unresolved_evidence_fails`
- `test_dual_canonical_evidence.py::test_resolved_and_unresolved_artifact_identities_distinct`
- `test_dual_canonical_evidence.py::test_unresolved_canonical_evidence_content`
- `test_evaluator_semantic_alignment.py::test_evaluator_result_invariant_to_tool_count_when_semantics_unchanged[1]`
- `test_evaluator_semantic_alignment.py::test_evaluator_result_invariant_to_tool_count_when_semantics_unchanged[2]`
- `test_evaluator_semantic_alignment.py::test_evaluator_result_invariant_to_tool_count_when_semantics_unchanged[3]`
- `test_evaluator_semantic_alignment.py::test_evaluator_result_invariant_to_tool_count_when_semantics_unchanged[6]`
- `test_evaluator_semantic_alignment.py::test_revision_semantic_violation_fails_despite_tool_trace_count`
- `test_evaluator_semantic_alignment.py::test_semantic_complete_passes_with_low_tool_trace_count`
- `test_evaluator_semantic_alignment.py::test_semantic_incomplete_fails_despite_high_tool_trace_count`
- `test_evidence_completion_gate.py::test_ai_incident_success_control_remains_eligible`
- `test_evidence_completion_gate.py::test_genuine_failure_run_14_equivalent_is_ineligible`
- `test_evidence_completion_gate.py::test_genuine_failure_run_8_equivalent_is_ineligible`
- `test_evidence_completion_gate.py::test_proxy_only_low_tool_control_remains_eligible`
- `test_evidence_completion_gate.py::test_tool_count_invariance[1]`
- `test_evidence_completion_gate.py::test_tool_count_invariance[2]`
- `test_evidence_completion_gate.py::test_tool_count_invariance[6]`
- `test_evidence_driven_reasoning.py::test_bad_comparison_prevents_resolved_outcome`
- `test_evidence_driven_reasoning.py::test_critic_rejects_forged_h3_with_healthy_telemetry_async`
- `test_evidence_driven_reasoning.py::test_evaluator_mutation_healthy_telemetry_fails`
- `test_evidence_driven_reasoning.py::test_full_happy_path_still_passes_evaluator`
- `test_evidence_driven_reasoning.py::test_real_understaffing_prevents_resolved_h2_rejection`
- `test_full_resolved_evidence_world.py::test_comparison_and_staffing_follow_up_gathered`
- `test_full_resolved_evidence_world.py::test_full_resolved_evidence_world_passes_evaluator`
- `test_full_resolved_evidence_world.py::test_no_telemetry_in_initial_evidence_nodes`
- `test_full_unresolved_evidence_world.py::test_full_unresolved_evidence_world_passes_evaluator`
- `test_full_unresolved_evidence_world.py::test_mutation_available_resolved_unavailable_unresolved`
- `test_full_unresolved_evidence_world.py::test_resolved_regression_still_passes`
- `test_full_unresolved_evidence_world.py::test_unresolved_challenge_remains_open`
- `test_full_unresolved_evidence_world.py::test_unresolved_forged_h1_fallback_fails`
- `test_full_unresolved_evidence_world.py::test_unresolved_forged_h2_fallback_fails`
- `test_full_unresolved_evidence_world.py::test_unresolved_forged_h3_supported_fails_critic`
- `test_full_unresolved_evidence_world.py::test_unresolved_positive_claim_set_passes_validation`
- `test_full_unresolved_evidence_world.py::test_unresolved_telemetry_provider_invoked_once`
- `test_incident_model_reasoning.py::test_application_survives_without_proof_evaluator`
- `test_incident_model_reasoning.py::test_golden_contract_model_semantics_to_validator_resolved`
- `test_incident_report_quality.py::test_cross_path_contamination_absent_from_decision_sections`
- `test_incident_report_quality.py::test_evaluator_evidence_matches_runtime_evaluation`
- `test_incident_report_quality.py::test_path_specific_limitations_in_evidence`
- `test_incident_report_quality.py::test_private_truth_labels_not_exposed_in_decision_sections`
- `test_incident_report_quality.py::test_report_safe_no_external_dependencies`
- `test_incident_report_quality.py::test_resolved_report_60_second_reader_contract`
- `test_incident_report_quality.py::test_unresolved_report_60_second_reader_contract`
- `test_single_execution_provenance.py::test_run_step_executes_telemetry_once_via_tool_runtime`
- `test_skeleton_integration.py::test_completion_gate_blocks_resolved_on_real_scenario_path`
- `test_skeleton_integration.py::test_completion_gate_required_on_resolved_path`
- `test_skeleton_integration.py::test_follow_up_uses_platform_tools_not_direct_fixture`
- `test_skeleton_integration.py::test_ground_truth_not_in_model_visible_blob`
- `test_skeleton_integration.py::test_parent_runner_integration_tampered_evidence_fails`
- `test_skeleton_integration.py::test_parent_runner_integration_valid_scenario_skeleton`
- `test_skeleton_integration.py::test_platform_proof_evidence_verifier_and_renderer`
- `test_skeleton_integration.py::test_resolved_skeleton_executes_platform_path`
- `test_skeleton_integration.py::test_summary_revised_with_missing_telemetry_evidence_fails`
- `test_strict_outcome_boundary.py::test_critic_failure_does_not_return_unresolved`
- `test_strict_outcome_boundary.py::test_valid_resolved_terminal_outcome`
- `test_strict_outcome_boundary.py::test_valid_unresolved_terminal_outcome`
- `test_tool_registry_instance_convergence.py::test_planner_and_dispatch_share_canonical_registry_instance`
- `test_tool_registry_instance_convergence.py::test_tool_contract_parity_between_planner_and_dispatch_registries`
