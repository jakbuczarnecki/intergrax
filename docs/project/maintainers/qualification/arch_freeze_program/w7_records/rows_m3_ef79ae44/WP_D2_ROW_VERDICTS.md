# WP-D2 row verdicts at the pinned M3: STA (8) and TRC (12)

Item AFS-W7-05-P284. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

M3 = IMPLEMENTATION_SHA = FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA = `ef79ae447d20f71099aea0a045c25c93f777cbe8`; final G2 = `75879377930b61c29c420ae3ab7aad2db47abc4e`; records read at `development` `524805e7c0f8df4f66d515de73d9ec1445b6384f`.

## Runs at M3

No run of `tests/qualification/state_x` or `trace_x` exists at M3 (`pt-b01-qualification` was not run at T3), so the row's own cited files were run once, at M3, in a clean detached worktree (`HEAD` = M3, `git status --porcelain` empty), Windows, Python 3.12, no xdist. Command shape: `uv run pytest <cited files of the area> -q --junit-xml=<run>.xml`.

| Run | Files | Result | sha256 of the JUnit file |
| --- | --- | --- | --- |
| S1 | 7 cited `state_x` files | exit 0; 573 tests, 567 passed, 6 skipped (1 baseline worktree absent, 5 `redis` module absent) | `64faee0225d5a5b7c89492ac2a2bc02976979aa53bd7a6cfe55275b64401eb20` |
| T1 | first 7 cited `trace_x` files | exit 0; 192 passed | `637491977330e19b27c62e781d00a85e8744bc6f03c2ae561dd9ff7a649e0e35` |
| T2 | other 6 cited `trace_x` files | exit 0; 176 passed | `5879747eb6be0da05aedd1512d0eecd75c55498f288817883268a845634884ef` |
| U1 | 15 cited `tests/unit` files, dependencies of extra `dev-ci` | exit 0; 475 passed, 0 skipped | `717f2c90e9c40c8c8668d2a1a326be6724e58b2c1791166f11086a93200d4b0b` |

Every `state_x` and `trace_x` test function named by these rows in the earlier verdict is present in S1, T1 or T2 (checked by name against the JUnit files).

## Row verdicts

Evidence files are abbreviated: `sx:X` = `tests/qualification/state_x/test_state_x_X.py`, `tx:X` = `tests/qualification/trace_x/test_trace_x_X.py`, `unit:X` = `tests/unit/X.py`. The test functions per row are those listed in `docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_ROW_AUDIT_9D91C812_evidence/WP_D2_ROW_AUDIT_VERDICT_9D91C812.md`; that file is cited for the selection only, not as evidence at M3.

| Row | Verdict | Class | Evidence at M3 (`ef79ae447d`) | Carry-forward proof | Closing action |
| --- | --- | --- | --- | --- | --- |
| FRZ-STA-01 | PASS | - | runs S1: `sx:final_parent`, `sx:final_r1_closed_world`, `sx:final_r1_r1_soundness` | not used: executed at M3 | none |
| FRZ-STA-02 | PASS | - | runs S1: `sx:final_parent`, `sx:final_r1_closed_world`, `sx:final_r1_r1_soundness` | not used: executed at M3 | none |
| FRZ-STA-03 | PASS | - | runs S1, U1: `sx:final_parent`, `sx:r3_auxiliary_durable_state`, `sx:r5_backup_restore`, `unit:queueing/test_afs_w7_05_equal_owner_claim`, `unit:queueing/test_afs_w7_05_kafka_offset_commit`, `unit:runtime/human/test_afs_w7_05_claim_reentry` | not used: executed at M3 | none |
| FRZ-STA-04 | PASS | - | runs S1, U1: `sx:final_parent`, `sx:r3_auxiliary_durable_state`, `sx:r6_recovery_branching`, `unit:runtime/human/test_afs_w7_05_pause_continuation_scope`, `unit:api/fastapi_core/runs/test_runs_tenant_binding`; `intergrax/debug/router.py`: the receipt and dead-letter routes are still the only callers of the two list methods (`git grep` at M3) | not used: executed at M3 | none |
| FRZ-STA-05 | PASS | - | runs S1, U1: `sx:final_parent`, `sx:r3_auxiliary_durable_state`, `sx:r2_decision_attempt_lineage`, `sx:r6_recovery_branching`, `unit:runtime/human/test_afs_w7_05_late_approval`, `unit:runtime/human/test_afs_w7_05_late_approval_routes`, `unit:runtime/human/test_afs_w7_05_human_answer_surfaces` | not used: executed at M3 | none |
| FRZ-STA-06 | PASS | - | runs S1, U1: `sx:final_parent`, `unit:runtime/nexus/test_fc1_nexus_loop_persistence_posture`, `unit:applications/_shared/test_fc1_harness_strict_persistence_wiring` | not used: executed at M3 | none |
| FRZ-STA-07 | PASS | - | runs S1: `sx:final_parent`, `sx:r2_decision_attempt_lineage`, `sx:r3_auxiliary_durable_state` | not used: executed at M3 | none |
| FRZ-STA-08 | PASS | - | runs S1, U1: `sx:final_parent`, `sx:r6_recovery_branching`, `sx:r3_auxiliary_durable_state`, `unit:applications/test_caller_metadata_ingress_refusal` | not used: executed at M3 | none |
| FRZ-TRC-01 | PASS | - | runs T1/T2: `tx:p2_execution_causal_reconstruction` | not used: executed at M3 | none |
| FRZ-TRC-02 | PASS | - | runs T1/T2: `tx:p1_identity_causality`, `tx:p1_r1_strict_lineage` | not used: executed at M3 | none |
| FRZ-TRC-03 | PASS | - | runs T1/T2: `tx:p3_tool_provider_effect_attribution` | not used: executed at M3 | none |
| FRZ-TRC-04 | PASS | - | runs T1/T2: `tx:p3_r1_governed_boundary_v2` | not used: executed at M3 | none |
| FRZ-TRC-05 | PASS | - | runs T1/T2: `tx:p4_model_context_attribution`, `tx:p4_r2_lifecycle` | not used: executed at M3 | none |
| FRZ-TRC-06 | PASS | - | runs T1/T2: `tx:p3_r1_governed_boundary_v2`, `tx:p3_tool_provider_effect_attribution` | not used: executed at M3 | none |
| FRZ-TRC-07 | PASS | - | runs T1/T2, U1: `tx:p5_r1_qualification_gates`, `unit:runtime/observability/reconstruction/test_p5_r1_policy_profile_provenance` | not used: executed at M3 | none |
| FRZ-TRC-08 | PASS | - | runs T1/T2, U1: `tx:p5_r1_qualification_gates`, `unit:runtime/observability/reconstruction/test_p5_r1_policy_profile_provenance`, `unit:applications/test_effective_profile_activation`, `unit:runtime/execution/test_host_task_revision_reentry` | not used: executed at M3 | none |
| FRZ-TRC-09 | PASS | - | runs T1/T2: `tx:p6_closed_world_gates` | not used: executed at M3 | none |
| FRZ-TRC-10 | PASS | - | runs T1/T2: `tx:p6_closed_world_gates` | not used: executed at M3 | none |
| FRZ-TRC-11 | PASS | - | runs T1/T2: `tx:p5_r2_closed_world_gates`, `tx:p5_r2_p4_reconstruction_gates`, `tx:p5_r2_p3_r2_configured_negative_e2e`, `tx:p5_r2_p3_r2_implementation_gates` | not used: executed at M3 | none |
| FRZ-TRC-12 | PASS | - | runs T1/T2: `tx:p1_identity_causality` | not used: executed at M3 | none |

## Counters

| Family | PASS | EXCLUDED | RESIDUAL | FAIL | NOT DETERMINABLE |
| --- | --- | --- | --- | --- | --- |
| STA (8) | 8 | 0 | 0 | 0 | 0 |
| TRC (12) | 12 | 0 | 0 | 0 | 0 |

## Owed by the Operator

Nothing for this package. No row of it relies on a RESIDUAL or an exclusion.

## Limits

- The 5 Redis-backed `state_x` cases did not run here (module absent). None of the 6 skipped state_x cases is a function named by a row.
- Requirement text of STA and TRC rows: the diff of the specification from `9d91c812` to `524805e7c0` shows no changed line naming a STA or TRC row.
- Deferred findings DF-222 to DF-224 (human decision persistence flags of hosts) were read against STA-06: the flag is an explicit configured waiver that `nexus_loop.py` requires in production mode; no failing fact for a row of this package.

## Findings for the deferred register

None.
