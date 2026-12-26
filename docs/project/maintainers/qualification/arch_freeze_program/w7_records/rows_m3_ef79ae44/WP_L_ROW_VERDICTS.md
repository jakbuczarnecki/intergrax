# W7 row verdicts at M3: package WP-L, family PRD (AFS-W7-15)

Item AFS-W7-05-P292. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

- M3 = `ef79ae447d20f71099aea0a045c25c93f777cbe8`; G2 = `75879377930b61c29c420ae3ab7aad2db47abc4e`. Records read at `origin/development` `524805e7c0f8df4f66d515de73d9ec1445b6384f`.
- Auditor: independent row auditor of WP-L; I wrote none of the audited code, tests, documents or evidence. This file sets no checklist or register status.
- Abbreviations: `Q/` = `tests/qualification/prod_q/`; `R_` = `Q/test_prod_q_r1_r7_q_`; `W/` = `docs/project/maintainers/qualification/arch_freeze_program/w7_records/`.

## Evidence sources

**Run L (mine, at exactly M3).** 21 files, one process, clean tree, `HEAD` = M3 before and after: `uv run --extra dev-ci --extra dev-unit-cert --extra llm-ollama pytest <files> -q -rs -p no:randomly --junitxml=WP_L_m3.xml`. Exit 0, `328 passed, 1 warning`, 0 failed, 0 skipped. JUnit sha256 `6f840ab0d08bda0df8d89fad731a5c2dadb9fb776c8a0c56d1d98d6fc2833364` (kept with the logs, not published). Files: `R_c_dim9_integrated_readiness_failure_gate.py`, `R_c_dim13_strict_process_restart_recovery_gate.py`, `R_c_dim14_stale_physical_unit_fail_closed_gate.py`, `R_c_dim16_strict_shutdown_lifecycle_gate.py`, `R_od_r2_03_single_node_production_profile_v1_gate.py`, `R_p2_strict_production_integrated_e2e.py`, `R_p2_c_http_execution_admission.py`, `R_package_b_strict_serving_wiring_gate.py`, `Q/test_prod_q_r1_strict_http_invocation_identity_qualification.py`, `Q/test_afs_prd05_s2b_same_process_strict_reopen_after_close.py`, `Q/test_afs_prd05_ig_f01_http_reentry_dispatch_denied.py`, `tests/qualification/pdc_x/d4/test_xd05_drain_background_work.py`, `tests/unit/runtime/interactions/test_fc3_inbound_verifier_fail_closed.py`, `tests/unit/hosting/engine/test_health_readiness.py`, `tests/unit/runtime/middleware/test_hook_runtime_guard_error_timeout_durable.py`, `tests/unit/applications/test_production_composition_architecture_gate.py`, `tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py`, `tests/unit/applications/test_product_catalog_cli.py`, the two LKW host files `test_lkw_host_indexing_governance_wiring.py` and `test_lkw_indexing_operation_profile.py`, and `tests/unit/applications/local_workspace_application/test_lkw_host_runtime_composition_authority.py`.

**CI (carried).** `ci full` run 51918289595 at `b7606d2721`, success, 16 of 16 non-skipped jobs (`arch_freeze_program/AFS_W4_04_FCS_T3_RECORD.md`; M3 ruling in `AFS_W6_11_M3_PIN_T3_RECORD.md`). Used only for gate-marked `tests/unit` files. It lists no JUnit, so such a node rests on its gate mark and the successful shard jobs.

**Carry-forward proof (spec 1.8a rule 2).** `git diff --stat b7606d2721 ef79ae447d -- . ':!docs'` names one file, `tests/qualification/ebh_7/_constants.py`; no PRD source, gate or `tests/unit` input differs.

**Against the earlier audit (`9d91c812`).** No result is carried from it: every node below ran at M3 or in the CI run above. `git diff --stat 9d91c8120c ef79ae447d` over `intergrax/hosting`, the four production process lifecycle, reconciliation, launcher and cleanup modules, `provider_invocation_lifecycle.py` and the PRD-12 procedure names only `hosting/engine/engine.py`, `health.py`, `ports.py`: import moves, a line join and removal of re-exports, behaviour-neutral.

## Verdicts

| Row | Verdict | Class | Evidence at M3 | Closing action |
| --- | --- | --- | --- | --- |
| FRZ-PRD-01 | EXCLUDED | X-1 (OD-AF-18) | Live-scoped row without architecture sub-row; stays OPEN. | none in W7 |
| FRZ-PRD-02 | EXCLUDED | X-1 (OD-AF-18) | Live-scoped row without architecture sub-row; stays OPEN. | none in W7 |
| FRZ-PRD-03 | PASS (A) | part B X-1 (OD-AF-18, OD-AF-27) | CI: `test_nt_prd_red_first_probes.py`, `test_fc2_queue_worker_fail_closed.py`, `test_afs_w7_10_lab_sandbox_tenant.py`. Run L: FC-3 inbound verifier nodes, `test_product_catalog_cli.py`. | - |
| FRZ-PRD-04 | PASS (A) | part B X-1 | Run L: `test_c_dim9_01..05`, `test_c_dim14_03`, the OD-R2-03 `pv1_h*`, `life_*`, `sfc_07` nodes, `test_p2_n02`, LKW composition files. | - |
| FRZ-PRD-05 | PASS | - | Run L: `test_c_dim16_*`, `test_afs_prd05_s2b`, hook guard durable nodes. CI: `test_nt_prd_05`, `_05b`. | - |
| FRZ-PRD-06 | PASS | - | Run L: the three degraded and unready nodes of `test_health_readiness.py`, Kafka fault recording nodes. | - |
| FRZ-PRD-07 | PASS | - | Run L: `test_p2c_01..06`, `test_p2_n02`. CI: `test_afs_w3_23_serving_classification.py`. Register: EDER-D-0070 `CLOSED_VERIFIED`. | - |
| FRZ-PRD-08 | PASS (A) | part B X-1 | CI: `test_rw_gates_production_only_bypass.py` (including its seeded-bypass node). Run L: `test_production_composition_architecture_gate.py`. Register: EDER-D-0364, D-0296, D-0344 `EXCEPTION_ACCEPTED` (D-0296 with a return condition, OD-AF-47 ruling 6, not extended here). | - |
| FRZ-PRD-09 | PASS | - | CI: `test_afs_w3_23_serving_classification.py`, `test_g01_direct_serving_count.py`. Run L: `test_c_dim9_*`, health readiness nodes. | - |
| FRZ-PRD-10 | PASS | - | Run L: `test_pb_s10`, `test_c_dim16_05`, `test_r12_asgi`, `test_r13_asgi`, Kafka terminal nodes. | - |
| FRZ-PRD-11 | PASS (A) | part B X-1 | CI: `test_fc2_capacity_fail_closed.py` (unqualified capacity builds no adapters and refuses scale mutation). | - |
| FRZ-PRD-12 | PASS (A) | part B X-1 | Document `qualification/PROD_Q_FRZ_PRD_12_RECOVERY_PROCEDURE.md`, unchanged since `9d91c812`. Run L: `test_c_dim13_*`, `test_pb_s10_*`, `test_ig_f01`, `test_xd05_*`. Its rows that claim no stored result still claim none. | - |

## Family counters

| PASS | PASS (A) | EXCLUDED | RESIDUAL | FAIL | NOT DETERMINABLE |
| --- | --- | --- | --- | --- | --- |
| 5 | 5 | 2 | 0 | 0 | 0 |

## Owed by the Operator

Nothing for a WP-L verdict.

## Notes (no verdict depends on them)

- Checklist rows FRZ-PRD-07 and FRZ-PRD-08 still carry the stale sentences named in the earlier verdict (independent audit of EDER-D-0070 "not performed"; residual record "PROPOSED and not accepted"). Document edit owed to the checklist owner.
- EDER-D-0181 is `TRIAGE_PENDING` and names FRZ-PRD-02 and FRZ-PRD-05 in a non-certification statement about external sandbox providers and provider trust. It is a register disposition (AFS-W7-10), not a failing fact of the PRD-05 criterion as read here; PRD-02 is excluded.

## Findings for the deferred register

None.

## Not checked

- The live parts under X-1 and the rows FRZ-PRD-01 and FRZ-PRD-02.
- Node outcomes inside `ci full` (no JUnit). The procedure rows of FRZ-PRD-12 that name no stored result, by run.
