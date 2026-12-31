# AFS-W7-05: evidence map for the refused rows at M3 (AFS-W7-05-P431)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

Factual mapping material for the next ruling on the rows refused in [the final row rulings](AFS_W7_05_FINAL_ROW_RULINGS_M3.md). It contains no verdict, upgrades nothing and no test was run to write it.

## Basis and conventions

- M3 = `af686cd497310f2133eae49caac86428a2a77546`. Facts are read at `bc63d6b688`; `git diff --name-only af686cd4 bc63d6b688 -- . ':!docs'` is empty.
- `W7/` = `docs/project/maintainers/qualification/arch_freeze_program/w7_records/`; `SX/` = `tests/qualification/state_x/`; row ids carry the prefix `FRZ-`.
- Digest = `W7/AFS_W7_05_FINAL_CERT_RUN_52758776104_digest.json` (counts and skip reasons per file; no node names).
- "not established" means this pass found no record that settles the point.

## a. `state_x`: the six skipped nodes

| Node (`SX/` file `::` node) | Skip condition and reason | What it asserts | Requirement or row ids named |
|---|---|---|---|
| `test_state_x_r3_auxiliary_durable_state.py::test_r3_r2_q25_redis_atomic_claim` (`SX/_r3_r2_qualification_tests.py:733`) | `_redis_store_or_skip` (`SX/_r3_r2_support.py:285-300`): `importorskip("redis")`, then skip on failed Redis ping at localhost:6379; "Redis unavailable for R3-R2 qualification: {exc}" | one claim is ACQUIRED, a second is BLOCKED_ACTIVE | none in the node; KNOWN_RED R21h-ENV-01 (`KNOWN_RED_REGISTER.md:148`) |
| `...::test_r3_r2_q26_redis_post_effect_uncertain` (`:746`) | same | a retry after lease expiry is UNCERTAIN | none in the node; R21h-ENV-02 |
| `...::test_r3_r2_q27_redis_completed_replay` (`:759`) | same | a completed operation replays as REPLAY_COMPLETED | none in the node; R21h-ENV-03 |
| `...::test_r3_r2_q28_redis_tenant_separation` (`:772`) | same | two tenants both ACQUIRED | none in the node; R21h-ENV-04 |
| `...::test_r3_r2_q29_redis_stale_fence_rejected` (`:781`) | same | a stale fence raises StaleClaimError on completion and on marking uncertain | none in the node; R21h-ENV-05 (`KNOWN_RED_REGISTER.md:152`) |
| `test_state_x_final_r1_r1_soundness.py::test_r1r1_q29_baseline_reproduction_performed` (`:165`) | `:168` skip when `.tmp/state-x-r1r1-baseline` is not a directory; "baseline worktree not present; operator may add at 4ed4c01d3ce5417fc902ace213d3a4f53c9064bc" | the four original failing node ids return a non-zero exit in that worktree (`:184`) | none in the node; OD-AF-29 R21h (`W7/AFS_W7_D1_R21_RULING_RECORDS.md:128-140`) |

The five Redis nodes are named by code and records (`W7/AFS_W7_D1_R21_RULING_RECORDS.md:135-136`); the digest gives only the count (5 skips, "Connection refused") for the file. The module docstrings name `STATE-X-R3` and `STATE-X-FINAL-R1-R1`, not FRZ rows.

Other records that name the six nodes:

- `W7/rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md:72` (note 3.4): HRN-05 is rated on the mechanisms that ran; a reader who requires the live Redis provider would rate it NOT DETERMINABLE.
- `W7/AFS_W7_D1_HARNESS_FINAL_RECORDS.md:383`: the A-Z scorecard cites the `state_x` run with the six skips.
- `W7/AFS_W7_D1_R21_RULING_RECORDS.md` section R21h: maps STA-04, STA-05, REC-01, REC-04, REC-06 (and names nodes for REC-05, 08, 09, 10, STA-08) to non-Redis nodes; "None of them is one of the five Redis nodes".
- `W7/rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md:60`: "None of the 6 skipped state_x cases is a function named by a row." (that file's STA rows).

### The 34 rows: what each verdict file cites

Governing verdict file per row: `W7/AFS_W7_T4_ROW_VERDICT_INDEX.md`. The carry record lists `state_x 13` (the whole suite) for every one of these rows; HRN-02 lists it among other areas (`W7/AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:186-307`). The table answers at the level of what the verdict file names.

| Rows | Cited `state_x` files or nodes | Any of the six cited |
|---|---|---|
| EXE-01, 02, 04, 05, 06, 07 | none (`WP_D1_ROW_VERDICTS.md:32-38`) | no |
| GOV-01, 02, 04..09 | none (`WP_D1_ROW_VERDICTS.md:39-47`) | no |
| STA-01, 02 | files `final_parent`, `final_r1_closed_world`, `final_r1_r1_soundness`; nodes per `W7/AFS_W7_ROW_AUDIT_9D91C812_evidence/WP_D2_ROW_AUDIT_VERDICT_9D91C812.md` (soundness q03, q04, q05, q14, q15) | no (file with a skipped node cited; the node is not) |
| STA-03, 04, 05, 07, 08 | `final_parent`, `r3_auxiliary_durable_state` and `r2`/`r5`/`r6` files with named nodes | no (same) |
| STA-06 | `final_parent` q10 | no |
| REC-01 | R32 q30, q32 (`WP_D1:49`) | no |
| REC-02 | R41 nodes (`:50`) | no |
| REC-03 | R6 q05, R41 (`:51`) | no |
| REC-04 | R6 q18, R32 q23 (`:52`) | no |
| REC-05 | R6 q03, q38 (`:53`) | no |
| REC-06 | R32 q32, R5Q1 q1 (`:54`) | no |
| REC-07 | R32 q30 (`:55`) | no |
| REC-08 | R5 q38, R5Q1 (`:56`) | no |
| REC-09 | R5Q1, R41 (`:57`) | no |
| REC-10 | R33 q13, R4 q05, R5Q1 (`:58`) | no |
| HRN-02 | scorecard runs of the whole suite (`AFS_W7_D1_HARNESS_FINAL_RECORDS.md:164,297,383`); the T4 confirmation `rows_m3_277d417a/WP_E_RERULING_T4_HRN02_CONFIRMATION.md` names no `state_x` node | yes, as part of the whole-suite run cited by the scorecard |
| HRN-05 | whole `state_x` suite (`WP_E_ROW_VERDICTS.md:53`) | yes |

`R32` = `SX/_r3_r2_qualification_tests.py`, `R33`, `R4`, `R41`, `R5`, `R5Q1`, `R6`: aliases in `WP_D1_ROW_VERDICTS.md:69-118`. The checklist rows REC-09 (`PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md:207`) and HRN-05 (`:294`) mention the Redis skips in their text. Why the carry record counts `state_x 13` for EXE and GOV rows whose WP_D1 verdict names no `state_x` node: not established.

## b. PRD-04, 05, 10, 12 and "local run L (`prod_q`)"

- The carry record uses the phrase at lines 147, 150, 279, 283.
- `W7/rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md:11` defines "Run L": 21 files at exactly M3, 328 passed, 0 failed, 0 skipped, JUnit sha256 `6f840ab0d08bda0df8d89fad731a5c2dadb9fb776c8a0c56d1d98d6fc2833364` (JUnit not published). Rows PRD-04, 05, 10, 12 are at lines 26, 27, 32, 34. So a file list for Run L is recorded in the governing verdict file; this differs from the ruling's "resolves to no recorded file set". Run L is not the set of 46 `prod_q` files: 11 of its files are under `prod_q/`, 1 under `pdc_x/`, 9 elsewhere.
- The run plan `W7/AFS_W7_05_FINAL_CERT_RUN_PLAN_M3.md` on branch `afs-w7-final-cert-profile` (`b0021e2d`, lines 30-34; not on `development`) resolves the four rows to the 21 files plus 2 (`pdc_x/xd/test_xd_05_host_background.py`, `tests/unit/architecture/test_nt_prd_red_first_probes.py`) and says 7 files were "not already among the 329". It does not name the 7: which 7 they are is not established.

Results in the digest for the 23 resolved files (passed / tests; every file has 0 skipped):

| File | Result |
|---|---|
| `prod_q/test_prod_q_r1_r7_q_c_dim9_integrated_readiness_failure_gate.py` | 6/6 |
| `prod_q/test_prod_q_r1_r7_q_c_dim13_strict_process_restart_recovery_gate.py` | 5/5 |
| `prod_q/test_prod_q_r1_r7_q_c_dim14_stale_physical_unit_fail_closed_gate.py` | 7/7 |
| `prod_q/test_prod_q_r1_r7_q_c_dim16_strict_shutdown_lifecycle_gate.py` | 18/18 |
| `prod_q/test_prod_q_r1_r7_q_od_r2_03_single_node_production_profile_v1_gate.py` | 33/34, 1 failed (the file holding the OD-AF-107 ext4 probe node) |
| `prod_q/test_prod_q_r1_r7_q_p2_strict_production_integrated_e2e.py` | 16/16 |
| `prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py` | 7/7 |
| `prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py` | 23/23 |
| `prod_q/test_prod_q_r1_strict_http_invocation_identity_qualification.py` | 42/42 |
| `prod_q/test_afs_prd05_s2b_same_process_strict_reopen_after_close.py` | 1/1 |
| `prod_q/test_afs_prd05_ig_f01_http_reentry_dispatch_denied.py` | 1/1 |
| `pdc_x/d4/test_xd05_drain_background_work.py` | 2/2 |
| `pdc_x/xd/test_xd_05_host_background.py` | 4/4 |
| `tests/unit/runtime/interactions/test_fc3_inbound_verifier_fail_closed.py` | 12/12 |
| `tests/unit/hosting/engine/test_health_readiness.py` | 5/5 |
| `tests/unit/runtime/middleware/test_hook_runtime_guard_error_timeout_durable.py` | 3/3 |
| `tests/unit/applications/test_production_composition_architecture_gate.py` | 3/3 |
| `tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py` | 100/100 |
| `tests/unit/applications/test_product_catalog_cli.py` | 10/10 |
| `applications/local_workspace_application/tests/host/test_lkw_host_indexing_governance_wiring.py` | 4/4 |
| `applications/local_workspace_application/tests/host/test_lkw_indexing_operation_profile.py` | 16/16 |
| `tests/unit/applications/local_workspace_application/test_lkw_host_runtime_composition_authority.py` | 13/13 |
| `tests/unit/architecture/test_nt_prd_red_first_probes.py` | 4/4 |

(`prod_q/` and `pdc_x/` are under `tests/qualification/`.)

## c. TYP-01 and the two `ebh_6` files

`tests/qualification/ebh_6/test_ebh_6_architecture_family_matrix_integrity.py` and `test_ebh_6_config_x_head_reconciliation.py` both exist at M3 (`git ls-tree af686cd4`: 17 test files). Neither is in the digest (15 `ebh_6` files).

| Run record | Tree against M3 (non-docs) | Per-file result for the two files |
|---|---|---|
| EBH-7 L3 run `52577791260`, replay head `5f0d22e1` (`EBH_7_B6_G9_VERDICT_RECORD.md:16-28`) | identical (diff empty) | the profile command in `ebh_7_p03_independent_replay/MANIFEST.json` at `5f0d22e1` (line 18) lists both as whole files; run: 769 tests, 0 failures, 9 skipped (registered TEN-E2E, XDM and staging-dir cases). Artifact `junit.xml` is not committed (sha256 `e6b769e8...`), so no per-file split is in git |
| `w6_audits/AFS_W6_11_B6_M3_G6_evidence/junit.xml`, head `b66a4797` | differs (884 files) | 6 and 4 test cases, none failed or skipped |
| `W7/AFS_W7_02_B6_M3_evidence/junit.xml`, test execution `026479a8` (old M3) | differs (1201 files) | 6 and 4 test cases listed (the XML does not parse; counted by text) |
| `W7/AFS_W7_10_evidence/l3_50872814980_*`, `026479a8` | differs | not read per file |

No W6-13 segment run includes `ebh_6`. The row's verdict file cites `test_ebh_6_q2d2_dual_path.py` and a `ua` ratchet test (`WP_H_ROW_VERDICTS.md:48`); it does not name the two files.

## d. AUD-07 and `test_drift_regressed.py`

- File exists at M3: `tests/qualification/ent_audit_x/unit/test_drift_regressed.py`. Verdict file: `WP_F_ROW_VERDICTS.md:33`.
- Per-file result at a whole-tree M3-identical checkout: not established (none found in committed evidence).
- Nightly `52499075405` at M3 ran `uv run pytest tests/qualification/ent_audit_x -q` (`.github/workflows/enterprise-audit-nightly.yml`): 433 passed, 189 skipped, success (`w6_audits/AFS_W6_13_M3_SUITE_RUNS_G9.md:171`). No per-file or per-node result is committed; whether any of the 189 skips is in this file is not established.
- `W7/AFS_W7_ROW_AUDIT_9D91C812_evidence/WP_F_ent_audit_x.xml`: 3 `test_drift_regressed` cases, all passed, at tree `9d91c812`. That tree differs from M3 outside docs (884 files), but `git diff 9d91c8120c af686cd4` over `intergrax/platform/enterprise_audit`, `tests/qualification/ent_audit_x` and the `enterprise-audit*.yml` workflows is empty.
- NEW and UNCHANGED: `WP_F_ROW_VERDICTS.md:33` records no repository test.

## e. `pdc_x` files of OWN-02..05, PLG-01, 03..08, DOC-05

Impact-map files (OD-AF-107): `pdc_x/xd/test_xd_12_evol_ent_audit.py`, `pdc_x/p6_impact/test_p6_impact_map_coverage.py`, `pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py`.

Governing file `W7/rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` (rows at lines 37, 40-51). Its run J1 (line 22) holds 10 `pdc_x` files, all under `d1`, `d3`, `d4`, `d5`, `d6`, `d8`. All results below are Seg F (`w6_audits/AFS_W6_13_M3_SUITE_RUNS_G9_evidence/seg-f.xml`, head `b720306f`, non-docs diff to M3 empty), 0 failed, 0 skipped. None of these files is in the final run digest.

| Row | `pdc_x` files named by the verdict file (Seg F passed) | Carry count | Impact-map file named |
|---|---|---|---|
| OWN-02 | `d8/test_d8_dedupe_and_aliases.py` (12) | 4 | no |
| OWN-03 | none | 4 | no |
| OWN-04 | `d1/test_d1_adversarial_lifecycle.py` (24; `test_r004*` cited) | 5 | no |
| OWN-05 | `d1/test_d1_discovery_owner.py` (6), `d3/test_d3_r023_context_window_source.py` (11), `d8/test_d8_dedupe_and_aliases.py` (12) | 5 | no |
| PLG-01 | `d5/test_d5_evaluators.py` (12; `test_r005*` cited) | 4 | no |
| PLG-03 | `d1/test_d1_discovery_owner.py` (6) | 5 | no |
| PLG-04 | none | 4 | no |
| PLG-05 | "PX/d6 30": count matches `d6/test_d6_amendment1_gap_closures.py` (16) + `d6/test_d6_plugin_provenance.py` (14) | 4 | no |
| PLG-06 | none | 4 | no |
| PLG-07 | none | 4 | no |
| PLG-08 | `d1/test_d1_skill_lifecycle.py` (17), `d1/test_d1_upgrade_retire.py` (21); T4 file `WP_J_RERULING_T4.md` names none | 6 | no |
| DOC-05 | `d4/test_d4_public_api_manifest.py` (7) | 4 | no |

The verdict file names no file under `pdc_x/xd/` or `pdc_x/p6_impact/`. The files that make up each row's carry count (4 to 6) are not listed in any record found: not established.

## f. The 26 `compat_x` rows

Final run, `compat_x`: 22 files, 332 passed, 1 failed (`test_ec04_compat_exact_delta_negative_controls.py::test_ec04_fixture_matches_ec03_exact_accepted_membership`, line 49), 0 skipped.

Under the carry record's area counts (`W7/AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md`), no row of the 26 cites `compat_x` only. Under the files the governing verdict file names, the picture differs, so both are given.

| Row | Carry record areas besides `compat_x 22` | Verdict file citation | Results for the other areas |
|---|---|---|---|
| CMP-01, 02, 04..08 | `ebh_6 1`, `pdc_x 144` (lines 240-247) | `compat_x` gate modules only, run R1 (`WP_H_ROW_VERDICTS.md:34-41`) | `ebh_6`: in final run; `pdc_x`: Seg F (3 impact-map reds and 1 syntax-gate red) |
| CMP-03 | same | `compat_x` gate modules and `pdc_x/d8/test_d8_versioning_and_durable_store.py` (`:36`) | as above |
| OBS-04, 07 | `enterprise_campaign 1` (206, 209) | run L3 (TRACE-X, OBS files; `WP_K_ROW_VERDICTS.md:37,40`) | `enterprise_campaign`: final run, 77 passed |
| REG-02, 03 | `qual_x 8` (285-286) | L1, L2, C1 (`WP_K:42-43`) | `qual_x`: final run, 98 passed |
| REG-05 | none listed; ruled evidence changed (288) | `compat_x` pin and other suites (`WP_K:45`, FAIL at `ef79ae44`) | OD-AF-85 point 6 does not carry (carry record line 56) |
| EVOL-01..10 | `evol_x 45`, `qual_x 8` (293-302) | R4: QUAL-X selection and `evol_x`; EVOL-04 says the COMPAT-X pin is not cited for its PASS (`WP_F_ROW_VERDICTS.md:37-46`) | `evol_x`: not in final run; Seg D2 292 passed |
| TYP-01 | `ebh_6 17`, `pdc_x 144` (168) | `ebh_6` q2d2 and a `ua` ratchet test (`WP_H:48`) | section c |
| DEBT-05 | `control_planes 11`, `mcp_server_x 9`, `pdc_x 144`, `tests/integration 6`, `tests/unit 35` (321) | exception register files run in L, D3, X (`WP_I_ROW_VERDICTS.md:26`) | final run: `control_planes` 79 passed; `mcp_server_x` not in it (Seg E 183 passed); integration files 22 passed, 12 skipped in total; which 6 are the row's is not established |
| FRZ-03 | `ebh_7 46`, `evol_x 45`, `qual_x 8` (325) | R3, R2, R4 (`WP_F:49`) | `ebh_7`: 3 files in final run (58 passed, 9 skipped); `evol_x`: Seg D2; `qual_x`: 98 passed |

A green `compat_x` result alone would therefore complete, at the level of verdict-file citations, at most CMP-01, 02, 04..08 (whose carry counts still list `ebh_6` and `pdc_x`). Whether that is enough is a ruling, not made here.
