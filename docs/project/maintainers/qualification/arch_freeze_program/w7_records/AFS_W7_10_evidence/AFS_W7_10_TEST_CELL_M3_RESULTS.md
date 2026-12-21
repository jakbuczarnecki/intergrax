# AFS-W7-10: M3 results for the test cells of the exception facts

Item AFS-W7-10, 2026-12-21. Facts at M3 = `026479a835588a281517cf302e390e6770b725bc`. The table has one row per test that a "Test covering it" cell of "Facts at M3 (2026-12-21)" in `platform_domain_completeness/PDC_EXCEPTION_REGISTER.md` and `PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md` cites as covering the fact (and the EX-D7-02 and EX-D8-02 block bullet). Tests a cell names only to say they do not cover it are not rows and are not counted. A file without a node is one cited item, the sum of its nodes in the XML. Each cell ends with a line "M3 results: every cited test has a passing result" or "M3 results: N of M cited tests have a passing result, none failed; ...". No cited test has a failed, errored or skipped result except where a row says skipped.

Two sources, both at M3:

1. The result XML of the AFS-W7-05 M3 runs (`ev_m3`, `m3final-ci`; not committed, base names given).
2. An orchestrator run at M3 of every cited test that source 1 did not contain, in a clean checkout at M3 (branch at `026479a835588a281517cf302e390e6770b725bc`): 131 test cases in ten runs plus one more test case run by me the same way afterwards (`tests_unit_queueing_producer_identity_behaviour.xml`, `tests/unit/queueing/test_rw_recovery_producer_identity_behaviour.py::test_vendor_sync_job_without_origin_principal_fails_closed`, rc=0); 132 test cases, 0 failed, 0 skipped. Its JUnit XML files are committed under `m3_cited_runs/` (only the `hostname` attribute value is replaced by `REDACTED`).

Command of the orchestrator run (one test area per pytest run, five runs at a time, node lists in the run's `tests_*.list`): `uv run --no-sync python -m pytest <nodes of the area> -q -rs -p no:randomly -o cache_dir=<dir> --basetemp=<dir> --junitxml=<area>.xml`, one run per area. Exit codes (rc), all 0:

- tests/unit/context rc=0
- tests/unit/core rc=0
- tests/unit/agent_distribution rc=0
- tests/unit/architecture rc=0
- tests/unit/applications rc=0
- tests/unit/hosting rc=0
- tests/unit/llm rc=0
- tests/unit/queueing rc=0
- tests/unit/runtime rc=0
- tests/integration/agent_distribution rc=0
- tests/unit/queueing (the one added node) rc=0

sha256 of each committed XML:

- `m3_cited_runs/tests_integration_agent_distribution.xml` `f30aa518f691c77055719a0378d15d6441230ae0bb2bf85d6eb1122a85acfa8c`
- `m3_cited_runs/tests_unit_agent_distribution.xml` `e1ab101b8ecc508fd91638f37b1671f6e2b4f9e83db64b6abb205b5ce1013bac`
- `m3_cited_runs/tests_unit_applications.xml` `827e5d80eac25df9b6332aef267a22c006e84a7087029de3c28c84a18d3d595d`
- `m3_cited_runs/tests_unit_architecture.xml` `1f6a21e83fe820903b9e6b1fbe9cfe94733118667db40e15b64efa2cb2a3de26`
- `m3_cited_runs/tests_unit_context.xml` `2155ebd43c1b32e7011c92b7a5f98c607a4d2afb730060ee4cc93d6aa18bab93`
- `m3_cited_runs/tests_unit_core.xml` `4f201a164c9df407c8758abfd739cc13b95de0111a31e7f9780edc71fb4150c0`
- `m3_cited_runs/tests_unit_hosting.xml` `be77e789b31cbf2fad41f11a57fc50eba0fc34e6ed9073208fc2237b50fa0975`
- `m3_cited_runs/tests_unit_llm.xml` `bffefa6ece2e0d4db14fa34f1963f234a9b45ae0b1e2630eb78cbf7a763813e2`
- `m3_cited_runs/tests_unit_queueing.xml` `dcf4080cf203c92e44f6ca855ded583d0186ba353011153e3a836a9a31a496b0`
- `m3_cited_runs/tests_unit_queueing_producer_identity_behaviour.xml` `dbb4b5f63275f795c5c071279f51e35d01f3a16e9e847a1952905d95d74b3bdb`
- `m3_cited_runs/tests_unit_runtime.xml` `43bbd86ecec50fe98b12c3c47949bb2bc74e8a71963edc6c1ac797e85b7d4240`

| Exception | Test | Result at M3 |
|---|---|---|
| EX-L-01, EX-L-11, EX-D3-04 | `tests/unit/architecture/test_rw_gates_scenario_get_steps_contract.py::test_every_scenario_agent_uses_the_canonical_get_steps_signature` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_architecture.xml) |
| EX-L-01, EX-L-11, EX-D3-04 | `tests/unit/architecture/test_rw_gates_scenario_get_steps_contract.py::test_every_scenario_get_steps_context_is_typed_runtime_execution_context` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_architecture.xml) |
| EX-L-02 | `tests/unit/tools/providers/test_rw_tenant_storage_workspace_keys.py::test_ten_02d_missing_tenant_or_sink_refused` | 1 passed (M3 XML set toolprov_0.xml) |
| EX-L-02 | `tests/unit/tools/providers/test_rw_tenant_storage_workspace_keys.py::test_ten_03a_foreign_namespace_key_refused` | 1 passed (M3 XML set toolprov_0.xml) |
| EX-L-02 | `tests/unit/tools/providers/test_rw_tenant_storage_workspace_keys.py::test_ten_02b_object_written_for_a_not_readable_as_b` | 1 passed (M3 XML set toolprov_0.xml) |
| EX-L-03 | `tests/unit/queueing/test_rw_recovery_no_double_execution.py::test_rw_rec_02_recovery_is_compare_and_set` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_queueing.xml) |
| EX-L-03 | `tests/unit/queueing/worker/test_ecs_s5_42_p35_ledger_claim_renewal.py::test_a_handler_that_outlives_the_lease_still_completes_its_ledger_entry` | 2 passed (M3 XML set x_unit_queueing.xml) |
| EX-L-03 | `tests/unit/queueing/worker/test_ecs_s5_42_p35_ledger_claim_renewal.py::test_the_same_handler_without_the_beat_is_refused_as_stale` | 2 passed (M3 XML set x_unit_queueing.xml) |
| EX-L-03 | `tests/unit/queueing/worker/test_ecs_s5_42_p35_ledger_claim_renewal.py::test_a_dead_workers_claim_still_expires_into_uncertain` | 2 passed (M3 XML set x_unit_queueing.xml) |
| EX-L-03 | `tests/unit/queueing/worker/test_ecs_s5_42_p36_wake_row_lease_renewal.py::test_a_handler_outliving_the_lease_keeps_its_row_and_settles_succeeded` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_queueing.xml) |
| EX-L-03 | `tests/unit/queueing/worker/test_ecs_s5_42_p36_wake_row_lease_renewal.py::test_a_claim_lost_mid_run_is_refused_and_never_overwritten` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_queueing.xml) |
| EX-L-03 | `tests/unit/queueing/worker/test_ecs_s5_42_p36_wake_row_lease_renewal.py::test_a_dead_worker_row_is_reclaimable_at_lease_end` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_queueing.xml) |
| EX-L-03 | `tests/unit/queueing/test_document_store_worker_loop_resilience.py::test_long_handler_keeps_its_row_through_lease_renewal_and_the_beat_ends_with_the_worker` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_queueing.xml) |
| EX-L-03 | `tests/unit/queueing/test_afs_w3_23_p9_queue_crash_recovery.py::test_recovery_keeps_running_index_of_a_row_whose_lease_is_live` | 1 passed (M3 XML set x_unit_queueing.xml) |
| EX-L-04 | `tests/unit/rag/vectorstore/test_frz_typ04_vectorstore_reflection_gate.py::test_vector_store_list_collections_resolves_explicit_cfg_and_default_paths` | 1 passed (M3 XML set x_unit_rag.xml) |
| EX-L-04 | `tests/unit/tools/providers/rag/test_list_collections.py::test_rag_list_collections_returns_inmemory_name` | 1 passed (M3 XML set toolprov_1.xml) |
| EX-L-04 | `tests/unit/rag/vectorstore/test_integration_vectorstore_bootstrap.py::test_create_vectorstore_from_integration_lab_opt_in_inmemory` | 1 passed (M3 XML set x_unit_rag.xml) |
| EX-L-04 | `tests/unit/tools/providers/vector_store/test_vector_store_tools.py::test_vector_store_list_collections` | 1 passed (M3 XML set toolprov_1.xml) |
| EX-L-05 | `tests/integration/rag/test_same_source_reingest_serialization.py::test_stale_inflight_publication_cannot_become_active_after_takeover` | 1 passed (M3 XML set x_integration_rag.xml) |
| EX-L-05 | `tests/integration/rag/test_same_source_reingest_serialization.py::test_stale_graph_topology_is_inactive_after_generation_takeover` | 1 passed (M3 XML set x_integration_rag.xml) |
| EX-L-05 | `tests/integration/rag/test_same_source_reingest_serialization.py::test_same_source_concurrent_reingest_serializes_to_one_version` | 1 passed (M3 XML set x_integration_rag.xml) |
| EX-L-05 | `tests/integration/rag/test_same_source_reingest_serialization.py::test_durable_source_operation_fencing_blocks_stale_owner` | 1 passed (M3 XML set x_integration_rag.xml) |
| EX-L-05 | `tests/integration/rag/test_graph_reingest_qualification.py::test_graphrag_source_reingest_replaces_vectors_and_graph_safely` | 1 passed (M3 XML set x_integration_rag.xml) |
| EX-L-05 | `tests/unit/tools/providers/rag/test_rag_scope.py::test_resolve_tenant_scoped_vectorstore_fails_closed_without_tenant` | 1 passed (M3 XML set toolprov_1.xml) |
| EX-L-06 | `tests/unit/queueing/test_rw_recovery_no_double_execution.py::test_rw_rec_01_stop_then_start_never_two_consumers` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_queueing.xml) |
| EX-L-07 | `tests/unit/llm_adapters/test_rw_runtime_refusal_normalization_matrix.py::test_every_implemented_tool_method_of_every_shipped_adapter_has_a_cell` | 1 passed (M3 XML set llmad_1.xml) |
| EX-L-07 | `tests/unit/llm_adapters/test_rw_runtime_refusal_normalization_matrix.py::test_every_registered_bedrock_codec_has_invoke_cells` | 1 passed (M3 XML set llmad_1.xml) |
| EX-L-07 | `tests/unit/llm_adapters/test_rw_runtime_refusal_normalization_matrix.py::test_the_provider_stop_signal_reaches_the_response` | 73 passed (M3 XML set llmad_1.xml) |
| EX-L-07 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py` | 52 passed (M3 XML set pdcx_3.xml) |
| EX-L-08 | `tests/unit/llm_adapters/test_rw_runtime_stream_open_breaker.py::test_a_stream_open_failure_trips_the_breaker` | 2 passed (M3 XML set llmad_1.xml) |
| EX-L-08 | `tests/unit/llm_adapters/test_rw_runtime_stream_open_breaker.py::test_a_retriable_stream_open_failure_is_retried_within_max_retries` | 2 passed (M3 XML set llmad_1.xml) |
| EX-L-09 | `tests/unit/applications/test_wf_tenant_evaluation_fail_closed.py::test_fail_closed_host_without_tenant_refused` | 6 passed (M3 XML set g_apps.xml) |
| EX-L-09 | `tests/unit/applications/test_rw_tenant_online_evaluation_observation.py::test_ten_04d_strict_host_without_tenant_refused` | 1 passed (M3 XML set g_apps.xml) |
| EX-L-09 | `tests/qualification/pdc_x/d5/test_d5_evidence_and_tenant.py::test_r015_application_wiring_binds_registry_to_the_tenant` | 1 passed (M3 XML set pdcx_1.xml) |
| EX-L-10 | `tests/unit/runtime/long_running/test_rw_recovery_uncertain_reconciler.py::test_rw_rec_07_permanent_failure_release_is_capped` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_runtime.xml) |
| EX-L-10 | `tests/unit/applications/test_harness_host_recurrence_wiring.py::test_unconfigured_host_schedules_nothing` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-L-10 | `tests/unit/applications/test_harness_host_recurrence_wiring.py::test_explicit_rules_win_over_env` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-L-10 | `tests/qualification/pdc_x/d7/test_d7_recurrence.py::test_materialization_is_idempotent_by_deterministic_occurrence_id` | 1 passed (M3 XML set pdcx_0.xml) |
| EX-L-13 | `tests/unit/architecture/test_rw_gates_trace_bridge_schema.py::test_unclassified_diagnostic_is_a_platform_signal_not_a_step_start` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_architecture.xml) |
| EX-D1-01 | `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py::test_sup_01a_unsigned_install_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-01 | `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py::test_sup_01b_tampered_upgrade_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-01 | `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py::test_sup_01c_forged_evidence_ref_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-01 | `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py::test_sup_01d_valid_attestation_admitted` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-01 | `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py::test_sup_01g_strict_serving_path_reverifies_attestation` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-01 | `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py::test_sup_01h_strict_serving_path_refuses_tampered_attestation` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-01 | `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py::test_sup_01i_record_without_stored_material_is_not_rechecked` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-01 | `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py::test_sup_02a_factory_requires_trust_composition` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-02 | `tests/unit/applications/governed_contractor/test_gca_strict_serving_trust_admission.py::test_revoked_digest_is_refused_through_composed_admin_service` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D1-02 | `tests/unit/applications/governed_contractor/test_gca_strict_serving_trust_admission.py::test_active_revision_is_refused_without_trust_admission` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D1-02 | `tests/unit/applications/governed_contractor/test_gca_strict_serving_trust_admission.py::test_package_trust_configuration_fails_closed` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D1-03 | `tests/qualification/pdc_x/d1_repair/test_d1_repair_emergency_authorization.py::test_entry_point_requires_a_principal_and_takes_no_caller_snapshot` | 1 passed (M3 XML set pdcx_2.xml) |
| EX-D1-03 | `tests/qualification/pdc_x/d1_repair/test_d1_repair_emergency_authorization.py::test_foreign_tenant_principal_cannot_force_a_rollback` | 1 passed (M3 XML set pdcx_2.xml) |
| EX-D1-03 | `tests/qualification/pdc_x/d1_repair/test_d1_repair_emergency_authorization.py::test_policy_deny_blocks_the_rollback` | 1 passed (M3 XML set pdcx_2.xml) |
| EX-D1-03 | `tests/qualification/pdc_x/d1_repair/test_d1_repair_emergency_authorization.py::test_authorized_principal_rolls_back_using_only_the_injected_revocation_source` | 1 passed (M3 XML set pdcx_2.xml) |
| EX-D1-03 | `tests/qualification/pdc_x/d1_repair/test_d1_repair_emergency_authorization.py::test_nothing_revoked_means_no_action_even_for_an_authorized_principal` | 1 passed (M3 XML set pdcx_2.xml) |
| EX-D1-03 | `tests/unit/agent_distribution/test_emergency_revocation_response.py::test_no_revocation_returns_no_action_without_mutations` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-03 | `tests/unit/agent_distribution/test_emergency_revocation_response.py::test_active_digest_revoked_triggers_safe_rollback` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-03 | `tests/unit/agent_distribution/test_emergency_revocation_response.py::test_prior_revision_also_revoked_blocks_rollback` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-03 | `tests/unit/agent_distribution/test_emergency_revocation_response.py::test_idempotent_retry_after_successful_rollback` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-03 | `tests/integration/agent_distribution/test_ac6_trust_lifecycle_e2e.py::test_ac6_active_digest_revocation_rolls_back_to_currently_trusted_prior_revision` | passed (orchestrator run at M3, m3_cited_runs/tests_integration_agent_distribution.xml) |
| EX-D1-03 | `tests/integration/agent_distribution/test_enterprise_projection_rehydration_e2e.py::test_enterprise_durable_f5_emergency_rollback_rehydrates_prior_revision` | passed (orchestrator run at M3, m3_cited_runs/tests_integration_agent_distribution.xml) |
| EX-D1-03 | `tests/unit/architecture/test_afs_not_composed_closed_world.py` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_architecture.xml) |
| EX-D1-04 | `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py::test_sup_03a_revoked_without_target_stops_serving` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-04 | `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py::test_sup_03c_evidence_unavailable_and_rollback_failed_stop` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_agent_distribution.xml) |
| EX-D1-07 | `tests/unit/applications/test_rw_recovery_durable_cas_projection.py::test_rw_rec_05_lifecycle_and_bindings_are_compared` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D1-07 | `tests/unit/applications/test_rw_recovery_durable_cas_projection.py::test_rw_rec_05c_different_slug_is_still_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D2-01 | `tests/unit/context/test_rw_trust_untrusted_never_system_role.py::test_untrusted_fragment_never_system_role` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_context.xml) |
| EX-D2-02 | `tests/unit/context/test_rw_trust_egress_default_most_restrictive.py::test_unclassified_fragment_is_withheld_from_provider` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_context.xml) |
| EX-D2-02 | `tests/unit/context/test_rw_trust_egress_default_most_restrictive.py::test_explicit_internal_fragment_passes` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_context.xml) |
| EX-D2-05 | `tests/unit/context/test_trust_fail_closed.py::test_nt_trust_05_planner_ledger_includes_tool_payload_tokens` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_context.xml) |
| EX-D2-05 | `tests/unit/context/test_trust_fail_closed.py::test_nt_trust_05_planner_base_message_ledger_includes_tool_call_arguments` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_context.xml) |
| EX-D2-06 | `tests/unit/applications/test_rw_tenant_strict_unscoped_memory.py::test_ten_08a_strict_unscoped_memory_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D2-06 | `tests/unit/applications/test_rw_tenant_strict_unscoped_memory.py::test_ten_08g_org_only_memory_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D2-06 | `tests/unit/applications/test_rw_tenant_strict_unscoped_memory.py::test_ten_08h_product_host_with_flag_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D2-07 | `tests/unit/llm/test_rw_trust_orphan_tool_call_id_strict.py::test_unmatched_tool_call_id_is_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_llm.xml) |
| EX-D3-01 | `tests/unit/llm_adapters/test_rw_runtime_timeout_enforced.py::test_the_configured_timeout_reaches_the_sdk_call` | 12 passed (M3 XML set llmad_0.xml) |
| EX-D3-01 | `tests/unit/llm_adapters/test_rw_runtime_timeout_enforced.py::test_an_adapter_that_cannot_forward_fails_closed_before_the_sdk` | 3 passed (M3 XML set llmad_0.xml) |
| EX-D3-03 | `tests/unit/llm_adapters/test_rw_runtime_typed_error_contract_v1.py::test_an_sdk_error_maps_to_its_typed_class_at_the_adapter_boundary` | 17 passed (M3 XML set llmad_1.xml) |
| EX-D4-01 | `tests/unit/hosting/test_rw_recovery_drain_wait_for_idle.py::test_rw_rec_04_engine_waits_for_idle_through_runner_seam` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_hosting.xml) |
| EX-D4-04 | `tests/unit/applications/test_rw_tenant_hosted_session_per_tenant.py::test_ten_01a_host_opens_session_under_host_tenant` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D4-04 | `tests/unit/applications/test_rw_tenant_hosted_session_per_tenant.py::test_ten_01b_two_tenants_two_backend_sessions` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D4-04 | `tests/unit/applications/test_rw_tenant_hosted_session_per_tenant.py::test_ten_01c_strict_host_without_tenant_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D4-04 | `tests/unit/applications/test_rw_tenant_hosted_session_per_tenant.py::test_ten_01d_blank_labels_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D4-04 | `tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py::test_lab_application_hands_the_named_sandbox_tenant_to_the_hosted_session` | 1 passed (M3 XML set x_unit_applications.xml) |
| EX-D4-04 | `tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py::test_lab_application_with_sandbox_host_and_no_sandbox_tenant_refuses` | 1 passed (M3 XML set x_unit_applications.xml) |
| EX-D4-05 | `tests/qualification/pdc_x/d4/test_d4_no_product_vocabulary.py::test_d05_business_agents_key_lives_on_the_application_side` | 1 passed (M3 XML set pdcx_2.xml) |
| EX-D4-05 | `tests/qualification/pdc_x/d4/test_d4_no_product_vocabulary.py::test_d05_same_hosts_keep_the_same_effective_behaviour` | 1 passed (M3 XML set pdcx_2.xml) |
| EX-D4-05 | `tests/qualification/pdc_x/d4/test_d4_no_product_vocabulary.py::test_d05_legacy_flat_key_round_trips_through_the_profile_payload` | 1 passed (M3 XML set pdcx_2.xml) |
| EX-D4-05 | `tests/qualification/pdc_x/d4/test_d4_no_product_vocabulary.py::test_d05_business_agents_wiring_fails_closed_on_invalid_or_unknown_keys` | 1 passed (M3 XML set pdcx_2.xml) |
| EX-D4-05 | `tests/qualification/pdc_x/d4/test_d4_no_product_vocabulary.py::test_r015_lkw_keys_live_on_the_product_side` | 1 passed (M3 XML set pdcx_2.xml) |
| EX-D4-05 | `tests/unit/applications/contracts/test_host_deployment_profile_business_agents_flag.py::test_host_deployment_profile_has_no_typed_business_agents_field` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D4-05 | `tests/unit/applications/contracts/test_host_deployment_profile_business_agents_flag.py::test_no_source_file_reads_the_attribute_from_a_host_deployment_profile` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D5-02 | `tests/qualification/pdc_x/d5/test_d5_evidence_and_tenant.py::test_r015_evidence_read_across_tenants_is_denied` | 1 passed (M3 XML set pdcx_1.xml) |
| EX-D5-02 | `tests/qualification/pdc_x/d5/test_d5_comparison.py::test_r010_comparison_rejects_other_dataset_or_tenant` | 1 passed (M3 XML set pdcx_3.xml) |
| EX-D5-02 | `tests/unit/architecture/test_rw_gates_eval_run_consumes_admitted_asset.py` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_architecture.xml) |
| EX-D5-04 | `tests/qualification/pdc_x/d5/test_d5_comparison.py::test_r010_comparison_rejects_other_dataset_or_tenant` | 1 passed (M3 XML set pdcx_3.xml) |
| EX-D5-04 | `tests/qualification/pdc_x/d5/test_d5_evidence_and_tenant.py::test_r015_cross_tenant_comparison_evidence_is_rejected` | 1 passed (M3 XML set pdcx_1.xml) |
| EX-D5-05 | `tests/unit/applications/test_wf_tenant_evaluation_fail_closed.py::test_fail_closed_host_without_tenant_refused` | 6 passed (M3 XML set g_apps.xml) |
| EX-D5-05 | `tests/unit/applications/test_rw_tenant_online_evaluation_observation.py::test_ten_04d_strict_host_without_tenant_refused` | 1 passed (M3 XML set g_apps.xml) |
| EX-D5-05 | `tests/unit/applications/test_rw_tenant_online_evaluation_observation.py::test_ten_04a_base_model_has_tenant_field` | 1 passed (M3 XML set g_apps.xml) |
| EX-D5-05 | `tests/unit/applications/test_rw_tenant_online_evaluation_observation.py::test_ten_04b_blank_tenant_rejected` | 1 passed (M3 XML set g_apps.xml) |
| EX-D5-05 | `tests/qualification/pdc_x/d5/test_d5_evidence_and_tenant.py::test_r015_untenanted_and_blank_tenant_fail_closed` | 2 passed (M3 XML set pdcx_1.xml) |
| EX-D6-01 | `tests/unit/runtime/security/test_rw_supply_audit_trail_tamper_evidence.py::test_sup_07a_modified_entry_detected` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_runtime.xml) |
| EX-D6-01 | `tests/unit/runtime/security/test_rw_supply_audit_trail_tamper_evidence.py::test_sup_07b_removed_interior_entry_detected` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_runtime.xml) |
| EX-D6-01 | `tests/unit/runtime/security/test_rw_supply_audit_trail_tamper_evidence.py::test_sup_07c_clean_chain_verifies` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_runtime.xml) |
| EX-D6-01 | `tests/unit/runtime/security/test_rw_supply_audit_trail_tamper_evidence.py::test_sup_17a_listing_reports_possible_truncation` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_runtime.xml) |
| EX-D6-02 | `tests/unit/applications/test_rw_supply_host_strict_security_composition.py::test_sup_08a_product_host_without_signing_secret_is_refused` | 1 passed (M3 XML set g_apps.xml) |
| EX-D6-02 | `tests/unit/applications/test_rw_supply_host_strict_security_composition.py::test_sup_08d_correctly_configured_product_host_builds` | 1 passed (M3 XML set g_apps.xml) |
| EX-D6-03 | `tests/unit/core/plugins/test_rw_supply_installed_file_digest.py::test_sup_06a_altered_installed_file_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_core.xml) |
| EX-D6-03 | `tests/unit/core/plugins/test_rw_supply_installed_file_digest.py::test_sup_06f_bytecode_cache_is_outside_the_digest` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_core.xml) |
| EX-D6-04 | `tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_security_trace.py::test_acc_10_invalid_api_key_is_unauthorized_before_execution` | 1 passed (M3 XML set mcp_server_x_0.xml) |
| EX-D6-04 | `tests/qualification/mcp_server_x/test_mcp_server_x_p7_l3_invoke_security.py` | 13 passed (M3 XML set mcp_server_x_1.xml) |
| EX-D6-04 | `tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_composition_exposure.py` | 24 passed (M3 XML set mcp_server_x_1.xml) |
| EX-D6-04 | `tests/unit/applications/test_rw_tenant_mcp_client_asserted_tenant.py` | 5 passed (M3 XML set t_ten10_mcp.xml) |
| EX-D6-05 | `tests/unit/applications/test_rw_supply_strict_validator_refuses_weak.py::test_sup_09a_short_signing_secret_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D6-05 | `tests/unit/applications/test_rw_supply_strict_validator_refuses_weak.py::test_sup_09b_disabled_defenses_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D6-05 | `tests/unit/applications/test_rw_supply_strict_validator_refuses_weak.py::test_sup_09d_plugin_discovery_without_policy_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D7-01 | `tests/unit/hosting/test_rw_recovery_drain_wait_for_idle.py::test_rw_rec_03_product_controller_drains_and_refuses_new_work` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_hosting.xml) |
| EX-D7-03 | `tests/unit/queueing/test_rw_recovery_producer_identity.py::test_rw_rec_08_every_production_enqueue_site_is_classified` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_queueing.xml) |
| EX-D7-03 | `tests/unit/queueing/test_rw_recovery_producer_identity.py::test_rw_rec_08_adopted_enqueue_sites_pass_identity` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_queueing.xml) |
| EX-D7-03 | `tests/unit/queueing/test_rw_recovery_producer_identity_behaviour.py::test_vendor_sync_job_without_origin_principal_fails_closed` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_queueing_producer_identity_behaviour.xml) |
| EX-D8-01 | `tests/unit/architecture/test_afs_w3_23_serving_classification.py::test_only_legal_and_local_workspace_compose_artifact_retention` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_architecture.xml) |
| EX-D8-01 | `tests/unit/architecture/test_afs_w3_23_serving_classification.py::test_other_strict_production_hosts_have_no_retention_sweep_consumer` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_architecture.xml) |
| EX-D8-01 | `tests/unit/architecture/test_afs_w3_23_serving_classification.py::test_retention_composes_nothing_and_deletes_nothing_by_default` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_architecture.xml) |
| EX-D8-01 | `tests/unit/applications/local_workspace_application/test_lkw_background_worker_authority.py::test_authority_assembly_order_before_worker_start` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D8-01 | `tests/qualification/pdc_x/p6_repair/test_p6r_d8_worker_bootstrap.py::test_compose_registers_the_retention_sweep_on_the_existing_registry` | 1 passed (M3 XML set pdcx_4.xml) |
| EX-D8-01 | `tests/qualification/pdc_x/p6_repair/test_p6r_d8_worker_bootstrap.py::test_the_worker_registry_builder_wires_the_sweep_only_when_a_store_is_supplied` | 1 passed (M3 XML set pdcx_4.xml) |
| EX-D8-03 | `tests/unit/tools/providers/test_rw_tenant_storage_workspace_keys.py::test_ten_02d_missing_tenant_or_sink_refused` | 1 passed (M3 XML set toolprov_0.xml) |
| EX-D8-03 | `tests/unit/tools/providers/test_rw_tenant_storage_workspace_keys.py::test_ten_03a_foreign_namespace_key_refused` | 1 passed (M3 XML set toolprov_0.xml) |
| EX-D8-04 | `tests/unit/runtime/nexus/test_rw_tenant_artifact_read_binding.py::test_ten_06a_read_by_other_run_refused` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_runtime.xml) |
| EX-D8-04 | `tests/unit/runtime/nexus/test_rw_tenant_artifact_read_binding.py::test_ten_06b_read_by_producing_run_allowed` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_runtime.xml) |
| EX-D7-02 / EX-D8-02 (block bullet) | `tests/unit/applications/test_harness_host_recurrence_wiring.py::test_explicit_rules_win_over_env` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D7-02 / EX-D8-02 (block bullet) | `tests/unit/applications/test_harness_host_recurrence_wiring.py::test_unconfigured_host_schedules_nothing` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_applications.xml) |
| EX-D7-02 / EX-D8-02 (block bullet) | `tests/qualification/pdc_x/d7/test_d7_recurrence.py::test_scheduler_materializes_next_one_shot_after_each_occurrence` | 1 passed (M3 XML set pdcx_0.xml) |
| EX-D7-02 / EX-D8-02 (block bullet) | `tests/qualification/pdc_x/d7/test_d7_dead_letter.py::test_retry_budget_exhaustion_reaches_terminal_dead_letter_with_reason_and_attempts` | 1 passed (M3 XML set pdcx_2.xml) |
| EX-D7-02 / EX-D8-02 (block bullet) | `tests/unit/runtime/task/test_worker_retention_composition.py` | passed (orchestrator run at M3, m3_cited_runs/tests_unit_runtime.xml) |
| EX-D7-02 / EX-D8-02 (block bullet) | `tests/qualification/pdc_x/p6_repair/test_p6r_d8_spill_wiring.py::test_without_a_store_or_for_small_output_behavior_is_unchanged` | 1 passed (M3 XML set pdcx_3.xml) |
| EX-D7-02 / EX-D8-02 (block bullet) | `tests/qualification/pdc_x/d8/test_xd09_spill_and_context_reference.py::test_resolving_a_reference_goes_through_the_governed_port` | 1 passed (M3 XML set pdcx_2.xml) |

Rows: 138.
