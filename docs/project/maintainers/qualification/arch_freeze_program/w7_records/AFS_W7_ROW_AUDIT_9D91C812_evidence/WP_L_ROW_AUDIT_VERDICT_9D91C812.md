# AFS-W7 row audit, package WP-L (family PRD)

## 1. Header

- Package: WP-L. Family: PRD (FRZ-PRD-01 to FRZ-PRD-12). Owning W7 task: AFS-W7-15. Item: AFS-W7-05-P82.
- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
- Audited SHA (NEW): `9d91c8120c83b6de36e1d7f164f78e351ee97002`. Previous candidate (OLD): `026479a835588a281517cf302e390e6770b725bc`.
- Documents read at `9d91c8120c83b6de36e1d7f164f78e351ee97002`. Scope records (`rows.tsv`, `changed_files.tsv`) read at `a804d6593af265adb1da876f7bfa9343d6b3f91d`.
- Run index branch `afs-w7-05-p70-run-index` at `2767e7304731afb86bbdded982fa1ef046fc3fde`.
- M3 is not pinned to NEW. These verdicts are prepared for a pin at exactly NEW and become W7 row verdicts only if M3 is pinned to exactly that SHA.
- Independence: I wrote none of the code, tests, documents or evidence audited here.
- This file changes no row status.

## 2. Counts

| Measure | Count |
| --- | --- |
| Rows in the package | 12 |
| PASS | 10 (FRZ-PRD-03 to FRZ-PRD-12) |
| FAIL | 0 |
| NOT DETERMINABLE | 0 |
| Outside W7 | 0 |
| Recorded exclusions, whole row, no verdict | 2 (FRZ-PRD-01, FRZ-PRD-02) |
| Recorded exclusions, live part only | 5 (FRZ-PRD-03, 04, 08, 11, 12) |

## 3. Rows

Run names are those of the run index (JUnit at NEW; all nodes named for a run are `passed` there). "ci full" is run 51553389970 attempt 2 (head NEW, conclusion success); it uploaded no JUnit, so a node cited from it rests on the gate mark of its file and on the named shard job being successful. "own" is a run of section 8. `prod_q/` stands for `tests/qualification/prod_q/test_prod_q_r1_r7_q_`.

| FRZ_ID | verdict | evidence at NEW (node names with run name, file:line) | delta reading | gap class and closing action |
| --- | --- | --- | --- | --- |
| FRZ-PRD-01 | excluded (X-1 whole row, OD-AF-18) | None required. The checklist states that the row has no architecture sub-row (DP-35). | Not read for a verdict. | None in W7. Stays OPEN. |
| FRZ-PRD-02 | excluded (X-1; no A part) | None required. Replaceability is judged on the RPL rows. | Not read for a verdict. | None in W7. Stays OPEN. |
| FRZ-PRD-03 | PASS (part A). Part B excluded, X-1. Criterion: unsupported configuration fails closed in STRICT, with a negative test. | `test_nt_prd_03_unsupported_queue_backend_must_not_fall_back_to_eager_celery` (`tests/unit/architecture/test_nt_prd_red_first_probes.py:29`, ci full governance-quality). `test_production_mode_with_queue_worker_enabled_raises`, `test_kafka_never_rewritten_to_celery`, `test_rabbitmq_never_rewritten_to_celery`, `test_enabled_false_with_celery_backend_in_production_mode_raises` (`tests/unit/applications/test_fc2_queue_worker_fail_closed.py:94,110,114,118`, ci full applications). `test_nt_fc3_int2_invalid_mode_raises_with_and_without_opt_in`, `test_nt_fc3_int11_product_env_lab_opt_in_forbidden` (`tests/unit/runtime/interactions/test_fc3_inbound_verifier_fail_closed.py:49,118`, runs `rt`, `config_x_2`). `test_a_blank_sandbox_tenant_is_refused` (`tests/unit/applications/test_afs_w7_10_lab_sandbox_tenant.py:89`, ci full applications). | Delta adds the blank lab sandbox tenant refusal (node above) and the product catalog declaration refusal (`tests/unit/applications/test_product_catalog_cli.py:44,54`, own `WP_L_delta`). | - |
| FRZ-PRD-04 | PASS (part A). Part B excluded, X-1. Criterion: startup lifecycle contract and fail-closed ordering. | `test_c_dim9_01` to `_05` (`prod_q/c_dim9_integrated_readiness_failure_gate.py:160-377`, `prod_q_0`). `test_c_dim14_03_strict_startup_fails_after_physical_loss` (`prod_q/c_dim14_stale_physical_unit_fail_closed_gate.py:230`, `prod_q_0`). `test_pv1_h01`, `_h02`, `_h06`, `_h08`, `test_life_01`, `_05`, `test_sfc_07_startup_failure_releases_writer_lock` (`prod_q/od_r2_03_single_node_production_profile_v1_gate.py:202-668`, `prod_q_0`). `test_p2_n02_reuse_d4_negative_matrix` (`prod_q/p2_strict_production_integrated_e2e.py:175`, `prod_q_0`). | `package_wiring.py`: the memory gate qualification now runs on a worker thread; every uncached call takes that path, failed proofs still give non-qualified evidence. The added ability to call it inside a running event loop has no dedicated node at NEW; narrowed out: it does not change ordering or fail-closed behaviour, and the three hosts that call it already submit it to their own worker thread. LKW composition, indexing governance and the new provisioning module: own `WP_L_lkw` (32 passed). Legal wiring: `test_legal_skills_follow_enabled_tools` (`tests/unit/applications/test_legal_host_skill_selection.py:49`, own `WP_L_delta`). | - |
| FRZ-PRD-05 | PASS. Criterion: shutdown and resource cleanup qualified. | `test_c_dim16_01` to `_08`, `_f01`, `_f02*`, `_f03` (`prod_q/c_dim16_strict_shutdown_lifecycle_gate.py:95-618`, `prod_q_0`). `test_afs_prd05_s2b_immediate_strict_reopen_after_close_is_refused` (`tests/qualification/prod_q/test_afs_prd05_s2b_same_process_strict_reopen_after_close.py`, `prod_q_0`). `test_hook_error_and_timeout_durable_after_store_reopen` (`tests/unit/runtime/middleware/test_hook_runtime_guard_error_timeout_durable.py:96`, `rt`). `test_nt_prd_05_entrypoint_uses_hosting_lifecycle_engine`, `test_nt_prd_05b_*` (`tests/unit/architecture/test_nt_prd_red_first_probes.py:14,43`, ci full governance-quality). | `intergrax/hosting`, `production_process_lifecycle.py` and `process_lifecycle_resource_cleanup.py` are unchanged OLD to NEW. Engine shutdown integration nodes also pass in own `WP_L_delta`. | - |
| FRZ-PRD-06 | PASS. Criterion: degraded behavior explicit. | `test_runtime_not_ready_blocks_gate`, `test_required_unhealthy_blocks_gate`, `test_optional_degraded_allows_ready` (`tests/unit/hosting/engine/test_health_readiness.py:60,78,116`, `health`). | `intergrax/hosting` unchanged. Degraded-path changes in Kafka and legal skill selection: own `WP_L_delta` (149 passed; legal node asserts the left-out skill behaviour). | - |
| FRZ-PRD-07 | PASS. Criterion: strict and lab semantics separated. | `test_p2c_01` to `_06` (`prod_q/p2_c_http_execution_admission.py:405-691`, `prod_q_0`). `test_p2_n02_reuse_d4_negative_matrix` (`prod_q_0`). `test_guard_refuses_strict_and_allows_other_modes`, `test_harness_application_serve_refuses_strict_mode_before_serving`, `test_lab_host_refuses_a_strict_profile_at_import` (`tests/unit/architecture/test_afs_w3_23_serving_classification.py:115,122,134`, ci full governance-quality). | Lab blank sandbox refusal and legal skill selection covered as above. Previous gap (class P, EDER-D-0070): the register row is now `CLOSED_VERIFIED` (closed at OLD; audit `w7_records/AFS_W7_10_evidence/EDER_D0070_AUDIT.md`), and the P2-C test passes again at NEW. | - |
| FRZ-PRD-08 | PASS (part A). Part B excluded, X-1. Criterion: production-only bypass count is 0 (gate). | `test_nt_prd_08_1_no_production_only_control_bypass`, `test_nt_prd_08_1_gate_detects_seeded_bypass`, `test_nt_prd_08_2_pis_only_create_fails_provenance_inventory`, `test_nt_prd_08_2_unreadable_history_fails_without_creating_it` (`tests/unit/architecture/test_rw_gates_production_only_bypass.py:95,117,194,236`, ci full governance-quality). `test_production_composition_modules_avoid_forbidden_import_roots`, `..._avoid_test_harness_fragments`, `test_production_process_composition_wires_capability_runtime_field` (`tests/unit/applications/test_production_composition_architecture_gate.py:50,62,74`, `x_unit_applications`). | The provisioning rows moved from the LKW host to `collaborative_operation_governance_provisioning.py`: own `WP_L_lkw`. Previous gap (class P, AFS-W7-17 residual): EDER-D-0364, D-0296 and D-0344 are `EXCEPTION_ACCEPTED` in the register; D-0296 is an explicit limitation with a return condition (OD-AF-47 ruling 6). The ruling is taken as recorded and not extended. | - |
| FRZ-PRD-09 | PASS. Criterion: production health, readiness and degraded-state semantics qualified. | `test_every_direct_uvicorn_run_site_is_a_listed_development_or_example_entrypoint` (`tests/unit/architecture/test_afs_w3_23_serving_classification.py:90`, ci full governance-quality). `test_direct_serving_sites_match_the_closed_count`, `test_production_serving_commands_use_the_hosted_runner` (`tests/unit/architecture/test_g01_direct_serving_count.py:109,118`, ci full governance-quality). `test_c_dim9_01` to `_05` (`prod_q_0`). The three health readiness nodes of FRZ-PRD-06 (`health`). | `doctor_health_app.py`, `apps.py`, `envs.py` now resolve the product catalog through the root declaration: `test_product_catalog_cli.py` (own `WP_L_delta`). | - |
| FRZ-PRD-10 | PASS. Criterion: terminal and critical failures operator-visible and actionable. | `test_pb_s10_command_shutdown_surfaces_close_incomplete_without_writer_release` (`prod_q/package_b_strict_serving_wiring_gate.py:276`, `prod_q_1`). `test_c_dim16_05_drain_failure_and_cleanup_failure_together` (`prod_q_0`). `test_r12_asgi_lifespan_body_and_shutdown_failure_preserves_both_without_completion_record`, `test_r13_asgi_lifespan_fatal_shutdown_propagates_without_invalid_exception_group` (`tests/qualification/prod_q/test_prod_q_r1_strict_http_invocation_identity_qualification.py:664,692`, `prod_q_0`). | Delta Kafka terminal paths: `test_handler_failure_is_recorded_then_committed`, `test_invalid_envelope_is_recorded_failed_and_committed`, `test_failure_to_record_a_message_fault_does_not_commit`, `test_unusable_message_is_logged_by_position_only_and_committed` (`tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py:239,356,401,421`, own `WP_L_delta`). | - |
| FRZ-PRD-11 | PASS (part A). Part B excluded, X-1. Criterion: capacity and overload behaviour bounded; unqualified capacity refuses mutations. | `test_product_wiring_without_cluster_is_unqualified_and_builds_no_adapters`, `test_unqualified_capacity_refuses_scale_mutation_through_application_scaling` (`tests/unit/runtime/capacity/test_fc2_capacity_fail_closed.py:94,106`, ci full runtime). | `intergrax/runtime/capacity` unchanged OLD to NEW. | - |
| FRZ-PRD-12 | PASS (part A). Part B excluded, X-1. Criterion: recovery responsibility and procedure explicit. | Document `qualification/PROD_Q_FRZ_PRD_12_RECOVERY_PROCEDURE.md` (10 conditions, each with action and responsible role). `test_c_dim13_01`, `_02_03`, `_04`, `_05` (`prod_q/c_dim13_strict_process_restart_recovery_gate.py:305-487`, `prod_q_1`). `test_pb_s10_*`, `test_ig_f01_http_request_reentry_same_invocation_second_dispatch_denied` (`prod_q_1`). Procedure row 9: the `test_xd05_*` nodes (`pdcx_0`). | The document is bound to OLD; `production_process_lifecycle.py`, `production_process_serving_reconciliation.py`, `strict_production_serving_launcher.py` and `process_lifecycle_resource_cleanup.py` are unchanged OLD to NEW. Its rows 4 to 7 claim no stored result; none is claimed here. | - |

Tree state of `prod_q_1`: the run index records tree `modified` (five tracked files under `platform_proofs/scenarios/ai_incident_investigation/output/`). No file under `tests/qualification/prod_q` names that scenario, so the `prod_q_1` nodes used above do not take those files as input.

Delta files mapped to PRD and narrowed out for all rows: scaffold generators (`build_deploy_doc.py`, `new_agent.py`), `platform_proofs/` scenario code and assets, `testing_support/` helpers, `.env.example` and README files. They are not host startup, shutdown, health, capacity, recovery or configuration admission code.

## 4. FAIL rows

None.

## 5. Operator questions (class O)

None.

## 6. Document edits owed and unsupported claims

No row verdict depends on these edits.

1. `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`, row FRZ-PRD-07 (line 264). Stale: "The independent audit that the ruling also requires is not performed by this entry and the EDER-D-0070 register row is not edited here." Text to append: "EDER-D-0070 is `CLOSED_VERIFIED` in the debt register at `026479a8` (independent audit `AFS_W7_10_evidence/EDER_D0070_AUDIT.md`); the earlier statements that the audit and the register edit are open are superseded."
2. Same file, row FRZ-PRD-08 (line 265). Stale: "The residual record `AFS_W7_17_RESIDUAL_QUALIFICATION_RECORD.md` is PROPOSED and not accepted." Text to append: "The entries EDER-D-0364, EDER-D-0296 and EDER-D-0344 are `EXCEPTION_ACCEPTED` in the debt register; EDER-D-0296 is an explicit limitation with a return condition (OD-AF-47 ruling 6). The sentence that the residual record is not accepted is superseded for these register dispositions." The same cell says the gate nodes "ran in CI full run 50854742120 only"; that describes an earlier candidate.
3. Historic record `AFS_W7_15_PRD_ROW_RECORD_M3PPPP.md` (no edit owed): it places the FC-3 inbound verifier nodes and the hook guard durable nodes in ci full. The FC-3 file is not gate-marked and the hook guard file is `no_ci`; at NEW both are evidenced by local runs.

## 7. Family requirements

The package orders name no family requirement beyond the rows and the two notes: the two OPERATOR-class rows stay OPEN (section 3), and the previous gaps of FRZ-PRD-07 and FRZ-PRD-08 are addressed in section 3.

## 8. Own runs

Command shape: `uv run --extra dev-ci --extra dev-unit-cert pytest <files> -q -rs -p no:randomly --basetemp=.tmp/pt/<short> --junitxml=.tmp/w7rows/<name>.xml`, one process at a time, in a worktree at NEW with a clean tree. 12 distinct test files. The sha256 values are those of the published copies (only the `hostname` value replaced by `redacted`).

| Run | Files | Exit | Result line | Published JUnit, sha256 |
| --- | --- | --- | --- | --- |
| delta | `tests/unit/applications/test_legal_host_skill_selection.py`, `test_product_catalog_cli.py`, three Kafka files under `tests/unit/queueing/`, `tests/unit/hosting/engine/test_w3_engine_shutdown_integration.py` | 0 | `149 passed in 107.61s` | `WP_L_delta.xml`, `b6b895ed0c458b0149dd7aca791102354472a2a672c693c6898145a1720ebbd8` |
| queue | `tests/unit/queueing/providers/test_broker_worker_base.py`, `test_afs_w7_05_equal_owner_claim.py`, `test_afs_w7_10_idempotency_claim.py` | 0 | `40 passed in 14.49s` | `WP_L_queue.xml`, `2cc11a8c13c254b37116a986645dcf2448f8cb6126d04026770819d746b9e46d` |
| lkw, first | `applications/local_workspace_application/tests/host/test_lkw_host_indexing_governance_wiring.py`, `test_lkw_indexing_operation_profile.py`, `tests/unit/applications/local_workspace_application/test_lkw_host_runtime_composition_authority.py` | 1 | `7 failed, 25 passed, 1 warning in 7.36s` | not published (kept with the logs) |
| lkw, second | the same three files, with `--extra llm-ollama` (the extra that the CI shard installs) | 0 | `32 passed, 1 warning in 19.19s` | `WP_L_lkw.xml`, `a58ad4c6530a66b647bf66070113f414d5591d203e15e76e7ce8dafa8f872727` |

Cause key of the red first run: `missing-dependency:ollama` (my command lacked the extra; `LLMAdapterDependencyError` or its consequence). Not a product defect.

The `delta` run printed a teardown warning "Task was destroyed but it is pending" from the health coordinator poll loop; no node failed.

## 9. Not checked

- The live parts under X-1, and FRZ-PRD-01 and FRZ-PRD-02.
- Node outcomes inside ci full (no JUnit was uploaded); the queue changes mapped to REL, SEC and TEN rather than PRD were not reviewed line by line here.
- Procedure rows 4 to 7 of the FRZ-PRD-12 document by test run.
- Matrix owner cells beyond FRZ-PRD-11 and FRZ-PRD-12.
