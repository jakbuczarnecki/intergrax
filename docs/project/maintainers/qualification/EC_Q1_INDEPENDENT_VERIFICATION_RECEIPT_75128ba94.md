# EC-Q1 independent verification receipt at 75128ba94

## Revision and role

- Revision verified: `75128ba94b8b2cc06c28a444af113c631be729cd` (`origin/development`, fetched; `git rev-parse HEAD` equal to this value on branch `igx/ec-q1-verification-75128ba94`).
- Verifier role: independent verifier. The verifier authored none of the product code, and is independent of the authors of #1357 to #1361 and of the earlier EC fixes. No product or test code was changed; this file is the only change.
- Environment: Windows 11, Python 3.12.11, free RAM at start 8.28 GB (>= 3 GB), suites run sequentially, no `-n`. Raw logs: `.tmp/proof/ec-q1/` (not committed).
- Deviation from the ordered command: `uv run pytest -q -p no:cacheprovider <paths>` aborts in this repository with `ERROR: Unknown config option: cache_dir` (exit 4, no tests ran; logs in `.tmp/proof/ec-q1/invalid_cacheprovider_attempt/`). All counted runs therefore use `uv run pytest -q <paths>`. A first, killed-late background script with the invalid flag overlapped in time with the start of the valid run; it only produced exit 4 "no tests ran" lines, and every counted result below is from the valid script, one invocation per row, exit code taken from the pytest process.
- Exit codes are the real pytest process exit codes. Skips are listed, never counted as passes.

## Per-row results

| Row | Command (paths) | Counts | Exit | Verdict |
| --- | --- | --- | --- | --- |
| EC-01 | `test_ebh_4_r1_nexus_encapsulation_gate.py`, `test_ebh_4_r1_r3_b6_r3_plugin_abi_gate.py`, `test_prod_q_r1_r7_d4_strict_production_gca_launcher.py`, `tests/qualification/pdc_x/d4`, `tests/qualification/pdc_x/d4_repair`, `test_agent_registry_projection_enforcement.py` | 110 passed, 1 warning | 0 | VERIFIED at 75128ba94 |
| EC-02 | 5 OTLP files (transport adapter, exporter, http transport, w5_h1 dependency contract, integration) | 66 passed | 0 | VERIFIED at 75128ba94 |
| EC-03/04 | `test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`, `test_prod_q_r1_r6_strict_gca_lifecycle.py` | 13 passed, 1 warning | 0 | VERIFIED at 75128ba94 |
| EC-10 | `tests/qualification/state_x/test_g02_citation_targets_exist.py`, `tests/qualification/test_g02_frz_row_evidence_inventory.py` (run together with the EC-13 file, see below) | 75 passed (combined with EC-13) | 0 | NOT VERIFIED: the citation existence gate is green, but the roadmap row also requires support-catalogue agreement and real restore test evidence; the restore suites (`tests/qualification/state_x/_r4_*`, `_r5_*`) are not collected by default and were not run, so the restore claim was not verified |
| EC-13 | `tests/qualification/ent_audit_x/unit/test_wd_fast_promotion_disclosure.py` | included in the 75 passed above | 0 | VERIFIED at 75128ba94, limited to what this test file covers (promotion disclosure negatives); the rendered audit report header itself was not independently inspected |
| EC-11 | `tests/unit/multimedia/test_rw_runtime_no_vendor_sdk_outside_providers.py` | 13 passed | 0 | VERIFIED at 75128ba94 |
| EC-20 | `test_runtime_context_governance.py`, `test_gov_x2_r3_post_run_tenant_contract.py`, `tests/unit/agents/test_reference_harness_strict.py` (files contain the 4 named node ids) | 18 passed | 0 | VERIFIED at 75128ba94 |
| EC-21 (a) | `tests/qualification/sched_01`, `tests/unit/runtime/long_running` | 1 failed, 133 passed, 10 skipped | 1 | NOT VERIFIED as a whole suite: 1 red (below); SCHED-Q1..Q15 and EC-E2 tests are green |
| EC-21 (b) | npsc5e_r2 durable resume, p0c6 terminal outcome, p0c5 cancellation continuity, `test_task_control_governed_resume.py` | 107 passed, 1 warning (662 s) | 0 | VERIFIED at 75128ba94 (the 10 failures recorded in the recertification document are not present at this revision) |
| EC-21 (c) | `test_ue_11gp_production_host_execution_gate.py`, nexus encapsulation gate, `test_ebh_2f_r1_host_execution_port_replaceability.py` | 15 passed | 0 | VERIFIED at 75128ba94 |
| EC-22 P4 | the 4 `test_trace_x_p5_r2_p4_*` files in `tests/unit/applications/integrations` | 23 passed, 3 skipped, session gate failed | 1 | see note: exit 1 is the `tests/unit/conftest.py` session gate "P4 integrity matrix missing passed evidence" because the matrix requires tests from 5 other modules that were not selected |
| EC-22 P4 (full matrix) | the 4 files plus `test_trace_x_p5_r2_p2_persistence.py`, `test_event_id_persistence_semantics.py`, `test_execution_integration_configuration_provenance.py`, `test_trace_x_p5_r2_p4_r2_requirement_spine.py`, `test_trace_x_p5_r2_p4_integration_configuration_provenance.py` | 148 passed, 3 skipped (redis package not installed) | 0 | VERIFIED at 75128ba94 except the 3 redis-dependent tests (environment skip, not executed) |
| EC-22 P3 | `tests/qualification/trace_x/test_trace_x_p5_r2_p3_r2_*` (3 files), `tests/unit/tools/test_marketplace_configured_execution_target_correlation_handler.py` | 42 passed | 0 | VERIFIED at 75128ba94 (these are the P3-R2 / P3-R2-R1 gates that supersede the R1-chain residual) |
| EC-08 | `tests/qualification/roadmap_replay_x` (including `test_ec03_prod_delta_disposition.py`), `compat_x/test_compat_x_pdc_x_p7_repin_delta.py`, `compat_x/test_ec04_compat_exact_delta_negative_controls.py` | 12 failed, 90 passed | 1 | NOT VERIFIED: 12 mechanical-gate reds (below) |

Other EC-01 evidence:

- Nexus encapsulation gate: 8 tests collected, all passed within the EC-01 run (8/8).
- `git grep -nE` for the four forbidden names (`_STRICT_HOST_RUNTIME_CONTEXT_BUILDER`, `register_strict_external_work_host_runtime_context_builder`, `_ensure_strict_external_work_runtime_context_builder_registered`, `_materialize_registry_projection_from_registry`) returns 7 lines, all in documentation or coordination files (the roadmap row, a coordination SPEC and REPORT, and 4 lines in an EQO JSON run record). Zero hits in `intergrax/`, `agents/`, `applications/`, `scripts/` and `tests/`. The mechanisms are absent from code. Output: `.tmp/proof/ec-q1/grep_forbidden.txt`.
- `MaterializedRegistryProjection(` call sites: 2. One production construction (`intergrax/applications/_shared/registry_projection.py:526`) and one test (`tests/unit/applications/test_registry_projection_ap10.py:793`). Output: `.tmp/proof/ec-q1/grep_mrp.txt`.

## Reds classified

1. EC-21 `tests/unit/runtime/long_running/test_partial_results.py::test_build_task_progress_view_aggregates_checkpoints` (assert `None == '2026-05-27T12:00:00+00:00'`). Cause: the test fixture uses `task_id="task_j5"`, but `Task` now requires a `TaskId` whose suffix matches `[0-9a-f]{32}`; `Task.model_validate` raises, and `build_task_progress_view` swallows the exception (`except Exception: pass` in `intergrax/runtime/long_running/partial_results.py`), so `human_request_expires_at` is `None`. Classification: stale test fixture against a tightened ID contract (not environment, not a pin); the swallowed validation error is a latent product weakness. It is not a SCHED-Q1..Q15 test and does not touch scheduling. Not owned by PT-Q04 or KR-15 as far as the verifier could find.
2. EC-08, 12 failures (identical in character; all are inventory or counter pins, none exercises runtime behaviour):
   - `test_roadmap_replay_x_b6_r2_reconciliation.py` (2): `ecap_counter_vs_mechanical:historical_evidence_invalidated_by_later_changes:0!=3`.
   - `test_roadmap_replay_x_mechanical_exit_gates.py` (3): production delta since DUP-X not empty (420 paths listed) and the same counter of 3.
   - `test_compat_x_pdc_x_p7_repin_delta.py` (7): compatibility inventory has drifted from the repinned counters (for example 1983 vs 1971 reconciliations, 510 vs 505 `compat.shim`, new `wire.persistence` and `internal_wire_call_not_public_compat_surface` candidates from ADAS and MCP bridge modules, fingerprint mismatch).
   Classification: stale pin / inventory drift after production changes since the DUP-X and PDC-X P7 pins; no product behaviour defect. The EC-08 roadmap row forbids repinning DUP-X inside EC, so ownership of the repin sits with ARCH-FREEZE (PT-Q04 pin work, see `arch_freeze_program/continuation/w5/PT-Q04_PREP.md`, which is prep only). The verifier classified this from the failing assertions and did not find a document that assigns these 12 tests to a ticket by name. The two other EC-08 gates, `test_ec03_prod_delta_disposition.py` and `test_ec04_compat_exact_delta_negative_controls.py`, are not in the failure list and passed.
3. EC-22 P4 exit 1 on the narrow selection: a session-finish gate in `tests/unit/conftest.py`, not a test failure; resolved by selecting the full matrix modules (row above, exit 0).
4. Skips: PostgreSQL qualification infrastructure unavailable (9 skips in long_running, including the PostgreSQL uncertain-source contract in `test_ec_e2_scheduler_residuals.py`), `celery` optional dependency (1 skip), `redis` package not installed (3 skips in the P4 suites). All are environment, so those code paths are not verified by this receipt.

## EC-21: SCHED-Q1..Q15 judged against code at 75128ba94

All named tests exist and passed in the EC-21 (a) run: Q1, Q2, Q3, Q4, Q6 (`test_sched_q6_stale_fence_cannot_complete_a_reclaimed_schedule`, `test_fenced_completion_rejected`, `test_active_claim_blocks_second_owner`), Q5 (`test_atomic_due_claim_exactly_one_winner`, `test_two_schedulers_single_resume_call`), Q7, Q8, Q9 (`test_expired_running_becomes_uncertain_no_second_resume`), Q10, Q11, Q12 (`test_sched_q12_...`, `test_cancel_active_running_rejected`), Q13, Q14, Q15 are PASS at this revision. `test_ec_e2_scheduler_residuals.py` (SQLite uncertain source, notify_channel precedence, resume-token idempotency) passed; only its PostgreSQL contract case was skipped (environment). The recertification document's earlier "10 failed" run (row 3) no longer reproduces: EC-21 (b) is 107 passed.

## EC-22: independent disposition of the two TRACE-X residuals

Both rows record production delta 0 and are documentation-plus-gate rows. This is a test-level disposition at 75128ba94 and not an audit of the row SHAs (`5f348257e` / `215f82f85` for the P3 row, `fcfd59e37` for the P4 row); closure signing stays with the Operator and ARCH-FREEZE.

- `TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1-R1` (target compatibility and intent identity): the behaviour it specifies is implemented and gated by the accepted successor TRACE-X-P5-R2-P3-R2 and P3-R2-R1; 42 gate tests pass with no skips. Disposition: supersede (lineage only) by P3-R2 / P3-R2-R1, no new work, no new trace mechanism.
- `TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1-R1` (ambiguous pin outcome, staging timestamp): concurrency, ambiguous-outcome and integrity-matrix gates pass (148 passed). Disposition: gates green at the current revision, closable as PASS_SCOPED to the named gate tests. Caveat: 3 tests need the `redis` package and were skipped, so the real-Redis variants are unverified.

## Summary

VERIFIED at 75128ba94: EC-01, EC-02, EC-03/04, EC-11, EC-13 (scoped), EC-20, EC-22 (dispositions above, redis-skip caveat). NOT VERIFIED: EC-10 (restore proof not run), EC-21 (one unrelated stale-fixture red in `test_partial_results.py`; SCHED-Q1..Q15 and EC-E2 pass), EC-08 (12 stale-pin mechanical reds, owned by the ARCH-FREEZE repin).
