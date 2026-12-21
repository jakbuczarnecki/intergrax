# AFS-W7-10 point 6, group B: local evidence at M3 (EVIDENCED-AT-M3 / PARTIAL / FAILED / NOT-LOCAL)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W7-10). Date: 2026-12-21. M3 = `026479a835588a281517cf302e390e6770b725bc`.

## KEY FINDING (F-0177, read first)

The five negative tests of `tests/qualification/ent_audit_x/acceptance/test_e03_semantic_wrappers_fail_not_skip.py` FAIL in the local Windows run at M3 (the agent broad-run guard refuses their inner pytester run). They did NOT pass in the local run, and no hosted run printed a per-test PASS line for them (the nightly workflow runs with `-q`). They were EXECUTED in both hosted runs of the enterprise-audit nightly workflow at M3 (runs 50854181566 FULL and 50854187977 FREEZE, job `ent-audit-nightly`): each run ended `431 passed, 189 skipped, 5 warnings` with no failure, the five nodes are listed in the warnings summary (a list that holds only tests that ran) and none is in the SKIPPED list. The pass is therefore shown by the run summary and the absence of any failure, not by a per-node PASS line. The `ci full` run 50854742120 did not run these nodes (its shards cover `tests/unit` trees and named files only). Details: section "F-0177 in the hosted runs at M3".

No register row is changed by this record. Row changes wait for the Operator ruling on point 6. The verdicts below are the ones found by the local run, unchanged.

## Publication notes

- The text below is the local result file as written. The `junit sha256` values quoted in the run table and in the Proposal sentences are the digests of the ORIGINAL local JUnit files. The files in [`AFS_W7_10_EDER_GROUP_B_evidence/`](AFS_W7_10_EDER_GROUP_B_evidence/) differ from the originals: the `hostname` attribute value is `REDACTED`, and in `d0278.xml` and `entaud.xml` the local checkout path prefix is removed and the local run-folder prefix is replaced by `LOCAL-RUN-FOLDER/` (they sat in failure and skip text). Digests of the committed files are in the table at the end.
- The `.log` and `.rc` files and the work folders are not published (they hold local paths). The exit code of each run is in the run table.
- Node-id lists were written with CRLF line endings; the published copies have LF (digests of both at the end).
- Command line of every run (the runner script body, local paths removed): from the checkout at M3, `uv run --no-sync python -m pytest <explicit test paths or node ids> -q -rs -p no:randomly -o cache_dir=<own cache dir> --basetemp=<own basetemp> --junitxml=<run>.xml`, with `PYTHONIOENCODING=utf-8`, exit code kept. The explicit paths are the "scope" column of the run table.

Tree: worktree at M3 026479a835588a281517cf302e390e6770b725bc; HEAD and `git status --short` checked before and after (unchanged, empty). Windows 11, `uv run --no-sync`. ENT_AUDIT_X_SEMANTIC, ENT_AUDIT_X_GATE_MATRIX, ENT_AUDIT_X_MODE unset. Flags: `-q -rs -p no:randomly`, own cache dir and basetemp per run, one test area per run, at most 3 parallel pytest processes. Artifacts per run were kept in a local run folder; the published ones are listed at the end.

## Key findings of the local run (as written)

1. FAILED, F-0177 (run `entaud`): 5 tests in `tests/qualification/ent_audit_x/acceptance/test_e03_semantic_wrappers_fail_not_skip.py` fail at M3 in a local run: `test_certifying_mode_fails_a_skipped_item[call]`, `[mark]`, `test_certifying_mode_fails_a_skipped_module`, `test_default_mode_keeps_skips`, `test_certifying_mode_leaves_xfail_unchanged`. All use `pytester` to start an inner pytest without a test path; the repository broad-run guard refuses it ("pytest refused a run without a test path"), so pytester raises "Pytest terminal summary report not found". The cause is the guard, not shown to be a wrapper regression, but these are the negative tests F-0177 relies on. I used no override. Needs: a run in the continuous-integration service (no guard) or a test fix that passes a path to the inner run. Unproven either way.
2. D-0278: Windows cannot prove descendant termination after parent exit. `test_prod_q_p0_int_d7_timeout_terminates_owned_child_after_parent_exits` is SKIPPED on Windows by design (no job-object mechanism), and the POSIX PGID test is skipped too. Not a failure; the row cannot close on Windows evidence.
3. D-0107: no test named for "dev bypass refused in production" (REQ-MCP-SEC-01) was found; the closest harness-auth and MCP negative tests pass.
4. D-0736: the 15 deferred security tests all PASS at M3 (the baseline file still records them as FAIL at historical A/B/C).

No other test failed.

Tally: EVIDENCED-AT-M3 3 (D-0736, D-0774, D-0362); PARTIAL 4 (D-0278, F-0092, D-0107, F-0172); FAILED 1 (F-0177 negative tests); NOT-LOCAL 8 (F-0019, D-0190, D-0191, D-0192, D-0227, D-0310, D-0319, F-0176).

## Run table

| run | scope | rc | passed | failed | skipped | junit sha256 |
|---|---|---|---|---|---|---|
| d0278 | tests/qualification/prod_q/test_prod_q_p0_integrity.py | 0 | 35 | 0 | 2 | b485d8ddfa0fc83e74a3d7a7d02561eb00cf309a761ee440a576530aeb07ac6b |
| f0092 | tests/qualification/pdc_x/d2_repair/test_d2r_task_scope_tenant.py | 0 | 8 | 0 | 0 | 9c7b01eb17fae98c52cd4f66d8f943c16748907977c456e46dbe92ed662ee6be |
| d0107 | tests/unit/applications/test_harness_auth.py | 0 | 22 | 0 | 0 | e43f5683bba89d4ddd4bfdbbf4335a2c9bf1b345935f7fe82d4b63d66c2550cd |
| d0107b | tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_security_trace.py + test_mcp_server_x_p7_l3_invoke_security.py | 0 | 41 | 0 | 0 | 7627ee68f08ef1126f840719b0bda2dec6f75909b7458add8c8dc7bbf7d3b93c |
| d0362 | tests/unit/applications/governed_contractor/test_prod_q_r1_r7_q_gca_sqlite_durable_recovery.py | 0 | 23 | 0 | 0 | 97b3aafa31e4247abe087b52ae42a7047624ab54e3caea9c75b3bdadd56eaef5 |
| d0736 | 15 node ids (CTRL-X matrix), all under tests/unit/runtime/security | 0 | 15 | 0 | 0 | 7e10874316aec6421212ede15c6590c1002c1f0bbd103e786a9118a37db1681c |
| d0774 | tests/qualification/evol_x (directory, 45 test files) | 0 | 292 | 0 | 0 | 3ec8fcb7d1ed8c293ff8ddcefce80846367990ea34aceefa046f818687d9f2a1 |
| entaud | tests/qualification/ent_audit_x/acceptance, env unset | 1 | 11 | 5 | 91 | 507985244259f1527323d2caa39216b867fcfec42967dd3cad99ff5cab318cfa |

Note: the first d0736 attempt reported "not found" for all 15 ids because my id list had CRLF line endings (tooling error, not a product result); log kept as `d0736_attempt1_crlf_notfound.log`. The rerun above is the record.

## D-0278 (PARTIAL)
Run `d0278`: 35 passed, 2 skipped, rc 0. File `tests/qualification/prod_q/test_prod_q_p0_integrity.py`. Passed: `test_prod_q_p0_int_d7_timeout_terminates_parent_and_child`, `test_prod_q_p0_int_d7_timeout_does_not_terminate_unrelated_process`, `test_prod_q_p0_int_d7_bounded_subprocess_timeout_insufficient_evidence`. SKIPPED: `test_prod_q_p0_int_d7_owned_pgid_is_popen_pid_without_getpgid_lookup` (POSIX only) and `test_prod_q_p0_int_d7_timeout_terminates_owned_child_after_parent_exits` (Windows: needs a job-object mechanism, architecture decision required). Full list: `d0278_nodeids.txt`.
Missing: POSIX run (hosted Linux runner) of the two skipped tests (NOT-LOCAL); on Windows a job-object mechanism or an accepted residual.
Proposal: "Windows run at M3 026479a8: tests/qualification/prod_q/test_prod_q_p0_integrity.py 35 passed, 2 skipped, junit sha256 b485d8ddfa0fc83e74a3d7a7d02561eb00cf309a761ee440a576530aeb07ac6b. Parent-plus-child termination and unrelated-process safety pass on Windows. The after-parent-exit descendant test and the POSIX PGID test are skipped on Windows; the POSIX result is pending. The row stays open until the POSIX result or an accepted residual is recorded."

## F-0019, D-0190, D-0191, D-0192 (NOT-LOCAL)
Need a live Redis service container (OD-AF-45 R2 workflow run; unit-tests.yml has no Redis service). Not run.
Proposal: "Live Redis idempotency matrix is a recorded limitation until the service-container run; env_proof PENDING."

## F-0092 (PARTIAL)
Run `f0092`: 8 passed, rc 0. File `tests/qualification/pdc_x/d2_repair/test_d2r_task_scope_tenant.py`: `test_f_d2_02_two_tenants_do_not_overwrite_each_others_task_memory`, `test_f_d2_02_a_tenant_cannot_forget_another_tenants_key`, `test_f_d2_02_forget_removes_only_the_requesting_tenants_entry`, `test_f_d2_02_tenant_qualification_is_injective`, `test_f_d2_02_task_remember_and_forget_run_the_governance_policy`, `test_f_d2_02_default_governance_still_admits_task_memory`, `test_f_d2_14_a_duck_typed_capability_exposing_its_tenant_is_guarded_like_the_wrapper`, `test_f_d2_02_scope_tenant_spoof_is_still_denied_before_any_capability_call`.
Caveat: the row's closure_condition is the AFS-W7-06 12/12 inventory; these tests show the namespace fix behaviour only.
Proposal: "Negative tests for the TASK-scope memory namespace pass at M3 026479a8: 8 passed (tests/qualification/pdc_x/d2_repair/test_d2r_task_scope_tenant.py), junit sha256 9c7b01eb17fae98c52cd4f66d8f943c16748907977c456e46dbe92ed662ee6be. The closed-world tenant inventory evidence is the separate AFS-W7-06 record."

## D-0107 (PARTIAL)
Runs `d0107` (22 passed) and `d0107b` (41 passed), rc 0. Relevant nodes: `tests/unit/applications/test_harness_auth.py::test_require_agent_platform_admin_auth_fail_closed`, `::test_sec_r1_idp_only_dependency_fail_closed`, `::test_sec_r1_idp_only_middleware_fail_closed`, `::test_sec_bnd_01_required_auth_fails_closed_at_startup`, `::test_sec_r1_explicit_local_dev_bypass` (positive, dev only), `::test_require_agent_platform_admin_auth_allows_dev_profile`; MCP (`tests/qualification/mcp_server_x/`): `test_acc_10_missing_credentials_is_unauthorized_before_execution`, `test_acc_10_invalid_api_key_is_unauthorized_before_execution`, `test_acc_10_invalid_bearer_key_is_unauthorized_before_execution`, `test_acc_10_rejected_identity_provider_token_is_unauthorized`, `test_acc_09_authorized_invoke_without_assertion_binds_principal_tenant`. Full ids: `d0107_nodeids.txt`, `d0107b_nodeids.txt`.
Gap: no test named for dev bypass refused in production; the gap register says R-P8-01 (host mounted without harness auth trusts client-asserted tenant/user) is an open scoped residual and I found no closing test (ACT-N11).
Proposal: "Harness-auth and MCP unauthorized-path negative tests pass at M3 026479a8: 22 passed (tests/unit/applications/test_harness_auth.py, sha256 e43f5683bba89d4ddd4bfdbbf4335a2c9bf1b345935f7fe82d4b63d66c2550cd) and 41 passed (mcp_server_x p7 l2 security trace and l3 invoke security, sha256 7627ee68f08ef1126f840719b0bda2dec6f75909b7458add8c8dc7bbf7d3b93c). The dev bypass is explicit and local. Closure of the R-P8-01 residual via ACT-N11 is not evidenced by these runs."

## D-0362 (EVIDENCED-AT-M3)
Run `d0362`: 23 passed, 0 failed, 0 skipped, rc 0. File `tests/unit/applications/governed_contractor/test_prod_q_r1_r7_q_gca_sqlite_durable_recovery.py`; list in `d0362_nodeids.txt`. Not run (available extension): `test_prod_q_r1_r7_q_impl_01_dual_sqlite_restart_qualification_q2.py`.
Proposal: "SQLite GCA durable recovery tests pass at M3 026479a8: 23 passed, 0 failed, 0 skipped (tests/unit/applications/governed_contractor/test_prod_q_r1_r7_q_gca_sqlite_durable_recovery.py), junit sha256 97b3aafa31e4247abe087b52ae42a7047624ab54e3caea9c75b3bdadd56eaef5."

## D-0736 (EVIDENCED-AT-M3)
The 15 are listed in `tests/qualification/control_planes/ctrl_x/test_ctrl_x_r2_security_baseline.py` (CTRL_X_SECURITY_FAILURE_MATRIX; owner QUAL-X). Ids in `d0736_ids.txt`: 1 in test_p0_safety_7_sandbox_isolation_fail_closed (`test_valid_sandbox_reaches_provider`), 7 in test_p0_safety_8_retry_redelivery_authorization, 5 in test_sec_ent, 2 in test_sec_planes_evol. Run `d0736`: 15 passed, rc 0.
Proposal: "The 15 security tests listed in the CTRL-X security baseline matrix (tests/qualification/control_planes/ctrl_x/test_ctrl_x_r2_security_baseline.py) pass at M3 026479a8: 15 passed, 0 failed, junit sha256 7e10874316aec6421212ede15c6590c1002c1f0bbd103e786a9118a37db1681c, ids in the junit file."

## D-0774 (EVIDENCED-AT-M3, scope caveat)
Run `d0774`: tests/qualification/evol_x, 292 passed, 0 failed, 0 skipped, rc 0, 620 s. This is the "EVOL-RUN at M3" option, not a re-audit or delta audit.
Proposal: "EVOL-X qualification tests run at M3 026479a8: 292 passed, 0 failed (tests/qualification/evol_x), junit sha256 3ec8fcb7d1ed8c293ff8ddcefce80846367990ea34aceefa046f818687d9f2a1. The TES 3c4a641b claim is restated as bound to TES plus the delta manifest, with this M3 run as current-tree test evidence."

## F-0172 (PARTIAL), F-0176 (NOT-LOCAL), F-0177 (FAILED sub-part)
Run `entaud`, env unset: 11 passed, 5 failed, 91 skipped. The 91 wrappers are not silent under `-rs`: each prints "semantic gate matrix requires ENT_AUDIT_X_SEMANTIC=1" (e.g. `test_ent_a_vbn_sqlite_effective.py:13`, `test_ent_a_vbn_silent_fallback.py:13`, `test_ent_a_vbn_reachability.py:13`). Without `-rs` the skips appear only as a count. Passed: `test_acceptance_runner_oracle` (3), `test_e03_debt_gate_content` (8, including `test_tracked_register_passes`). Failed: the 5 nodes of Key finding 1. So "certifying run with env unset fails (negative test)" is NOT evidenced; only the visible skip reason is.
Not answered by any run: nightly execution of the wrappers and AUD-ENF-1 (workflow facts); F-0172 A6-006 and the NPSC-4.2 record; F-0176 family-level frz_coverage mapping (artifact content).
Proposal F-0177: "Without env at M3 026479a8 the semantic wrappers skip with a stated reason (91 skips naming ENT_AUDIT_X_SEMANTIC=1; junit sha256 507985244259f1527323d2caa39216b867fcfec42967dd3cad99ff5cab318cfa). The 5 negative tests that show a certifying run fails a skip did not pass under the local broad-run guard and need a run in the hosted pipeline. Nightly execution of the wrappers is not evidenced."
Proposal F-0172 and F-0176: "No closing run exists at M3; the debt stays stated."

## D-0227 (NOT-LOCAL)
Needs the GitHub ruleset read-back (remote read of GitHub settings) and a boundary-gates run in the hosted pipeline. Not run.

## D-0310, D-0319 (NOT-LOCAL)
Need a new independent audit record. Nothing to run.
Proposal: "Independent audit record not yet issued; debt stated."

## F-0177 in the hosted runs at M3

Question: did the five nodes of `test_e03_semantic_wrappers_fail_not_skip.py` pass in the hosted runs at M3?

| Run | Workflow | Head SHA | Conclusion | Job | Artifact |
|---|---|---|---|---|---|
| 50854181566 | Enterprise audit nightly (ENT-AUDIT-X), mode FULL | M3 | success | `ent-audit-nightly` (job 156958709799) | `ent-audit-nightly-FULL` |
| 50854187977 | Enterprise audit nightly (ENT-AUDIT-X), mode FREEZE | M3 | success | `ent-audit-nightly` (job 156958722958) | `ent-audit-nightly-FREEZE` |
| 50854742120 | ci full | M3 | success | 14 shard and gate jobs, `gate-tests`, `gate-closeout` | none |

Findings (read-only: `gh run view <id> --json jobs`, `gh run download`, `gh run view <id> --log`):

- The nightly workflow step is `uv run pytest tests/qualification/ent_audit_x -q` (`.github/workflows/enterprise-audit-nightly.yml` at M3, line 33). It passes a test path, so the broad-run refusal that blocks the inner pytester run on the local machine does not arise on the hosted runner. The step ended `431 passed, 189 skipped, 5 warnings in 54.66s` (FULL) and `431 passed, 189 skipped, 5 warnings in 53.36s` (FREEZE), with no `failed` and no `error` count.
- The five nodes (`test_certifying_mode_fails_a_skipped_item[call]`, `[mark]`, `test_certifying_mode_fails_a_skipped_module`, `test_default_mode_keeps_skips`, `test_certifying_mode_leaves_xfail_unchanged`) appear in the "warnings summary" of both logs (the 5 warnings), which lists tests that ran, and in neither SKIPPED list (the skips are the 91 semantic wrappers, the L3 tests and one Windows-only test). So the five nodes ran and did not fail. The run is quiet (`-q`), so there is no individual `PASSED` line for them.
- The two artifacts hold `enterprise_audit_outcomes.json`, `enterprise_audit_report.json`, `enterprise_audit_report.md`, `frz_coverage.v1.json` (and `vbn_domains.v1.json` in FULL). None names the five nodes; they are launcher outputs, not test results.
- The `ci full` run (50854742120) has no `ent_audit_x` path in any shard command (the shards run `tests/unit` trees and named files). The pull-request workflow `enterprise-audit.yml` at M3 runs `tests/qualification/ent_audit_x/unit`, `/integration` and `/l3` only, not `/acceptance`. The nightly workflow is therefore the only hosted run of these five nodes.
- Result for the record: PASSED in the hosted runs, shown by the run summary (executed, not skipped, no failure) and not by a per-node PASS line; local run: FAILED (guard). The local failure is a property of the local broad-run guard on the inner pytester run, not shown to be a wrapper regression. The statement above that the five negative tests "need a run in the hosted pipeline" is answered by these two runs. The F-0177 row itself is not changed here (the family-level `frz_coverage` mapping, F-0176, and the nightly-schedule question stay as stated above).
- The hosted logs and artifacts are held locally and are not published.

## Integrity
HEAD 026479a835588a281517cf302e390e6770b725bc and empty `git status --short` confirmed after the last run. No tracked file edited, no commit, no push.

## Published evidence files and digests

Published sha256 = the file in this repository. Original sha256 = the local original (not published). JUnit files differ only as stated in the publication notes; the node lists differ only by CRLF to LF.

| File (in `AFS_W7_10_EDER_GROUP_B_evidence/`) | Published sha256 | Original sha256 (local) |
|---|---|---|
| `d0107.xml` | `b52c9349913af5e0a564d6594eb26b0a843f07a8b5b4cf078a33d5637500dc13` | `e43f5683bba89d4ddd4bfdbbf4335a2c9bf1b345935f7fe82d4b63d66c2550cd` |
| `d0107b.xml` | `b16f36acf9982627bbaca90c492c3245e492021a25708915444adaa8dce19377` | `7627ee68f08ef1126f840719b0bda2dec6f75909b7458add8c8dc7bbf7d3b93c` |
| `d0278.xml` | `64c3477e465affdfc5abfa71f68a9c50458c3499dd7842fb94f81f50d8fe4301` | `b485d8ddfa0fc83e74a3d7a7d02561eb00cf309a761ee440a576530aeb07ac6b` |
| `d0362.xml` | `7ff25297362b716ed801e802f51ffa8bd65c6bb6f343509261be991a12649c58` | `97b3aafa31e4247abe087b52ae42a7047624ab54e3caea9c75b3bdadd56eaef5` |
| `d0736.xml` | `9c9bae87aea9f5b25644b12ba9a4a79b1b42ff4afe7f90d431dd6624ba33b7d2` | `7e10874316aec6421212ede15c6590c1002c1f0bbd103e786a9118a37db1681c` |
| `d0774.xml` | `012011daccedb6bd60ea965fa3d6f1ae73c0345911e4c1705431c1c0acf86564` | `3ec8fcb7d1ed8c293ff8ddcefce80846367990ea34aceefa046f818687d9f2a1` |
| `entaud.xml` | `d6e7ebbd81af8f7f8517680ec7d0779a1302a507d79e7f8192d32286731067d1` | `507985244259f1527323d2caa39216b867fcfec42967dd3cad99ff5cab318cfa` |
| `f0092.xml` | `cc49ffefcc804ab518dc61199778ef4a70742e96b878adfe09b2025dc86b90c4` | `9c7b01eb17fae98c52cd4f66d8f943c16748907977c456e46dbe92ed662ee6be` |
| `d0278_nodeids.txt` | `f14e32f440d8b9bd47fbf487536ac3c082bf40d59a4ebbc441e68fcae06a5d0d` | `16238c38271381a93eae0e51ddaea7057612dece3422677a8b3d2ae4e3b4e409` |
| `d0107_nodeids.txt` | `49429ecba454b60642ef4986cc50f834e35d2d543de324f2929fccdd6a6c1e19` | `ca0a7df34f4157a4e7390c86a8df794234f97b9c4d2bb53cfb6938a4e0f52646` |
| `d0362_nodeids.txt` | `742d38992feaa92d9c4ac9444cc18e314f11abe95289cbb483565b19e00044b0` | `2290c201e2ca940f8b2f9b9e7117d8457a6adffcdeb251ccdda9e1b35af809d7` |
| `d0736_nodeids.txt` | `1cd3bad919a9e4c1addbdc0b119bb385bcd6a4ac68a1b6cb8cd342c6e6ef6458` | `fb7b0229160bc1d5897d542593d024a4aa720e5800fdfe40f3d3c08b2fa77e63` |
| `d0736_ids.txt` | `838b9f9253db486805a70654d31e10ddc8af8d2951d94b664af021c5c6a44ae9` | `70a9f6b35a15449120e5d9c141c9471863b67bfd6aa02de28575cefb884fda69` |
| `d0774_nodeids.txt` | `442d7512073c4558ee90919df9938e37c05edd53fc1d87823612f3bd4b42025d` | `f168d9dcde41ffc5728635eec0e23ae7365a4ef0becb0639c4c9b6f27127d39e` |
| `entaud_nodeids.txt` | `2234c7d02b2cfba2c30cbcc11a50e4d2c85d3c16c89474260c9121b2b3b694f3` | `d11854e7b776c78150e4b9a674d32ed58a15a799beced8e8bb4183dbe2605aa0` |
| `f0092_nodeids.txt` | `152670d0c446585d16ca7a136678835fd28075b8036f2ce2c395ae613e91813b` | `9594a2e6f32c369d7b72abd4f15820aab70745f1160e210bf1e131aa971a3b87` |

Run to file: `d0278.xml` (D-0278), `f0092.xml` (F-0092), `d0107.xml` and `d0107b.xml` (D-0107), `d0362.xml` (D-0362), `d0736.xml` with `d0736_nodeids.txt` and `d0736_ids.txt` (D-0736), `d0774.xml` (D-0774), `entaud.xml` (F-0172, F-0176, F-0177). `d0107b` has no separate node list.

## Register status

No register row is changed by this record: `register.jsonl` is not edited and no checklist status cell is changed. Changes wait for the Operator ruling on point 6.
