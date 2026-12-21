# AFS-W7-05 M3 documentation closing record (rows PRD-07, REG-05, REG-07 and run facts)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md
Item: AFS-W7-05. Date: 2026-12-21. M3 = `026479a835588a281517cf302e390e6770b725bc`. G2 = `a07699795568a1778e1e7a49528eaccc4d3ee721`.

This record states facts and cites evidence. It changes no requirement, no acceptance criterion and no row status. The independent row audit judges the rows. It does not decide any matter reserved to the Operator (FRZ-DEBT-04, FRZ-SEC-09 part A and the held-path phase stay pending).

## 1. FRZ-PRD-07 and EDER-D-0070: the P2-C HTTP admission test at M3

OD-AF-41 ruling 3 sets the closing condition of EDER-D-0070 (OD-HIST03-B): the P2-C HTTP admission test passes at M3, with a committed log or JUnit, plus an independent audit.

- Committed JUnit: [`AFS_W7_05_M3_evidence/prod_q_0.xml`](AFS_W7_05_M3_evidence/prod_q_0.xml), 43442 bytes, sha256 `907a6059c0fa28bceb4377a0d0d63d1dff0a0a29d532989381c76364905a8d2e` (taken from the file as stored; the file is not edited).
- Run: suite `tests/qualification/prod_q` shard 0 of the M3 local run set, clean worktree at M3, exit 0, `233 passed, 1 warning in 276.85s` (pytest summary of the same run; JUnit header: tests=233, failures=0, errors=0, skipped=0, timestamp 2026-12-21T18:23:29+01:00).
- The P2-C class in that file is `tests.qualification.prod_q.test_prod_q_r1_r7_q_p2_c_http_execution_admission` (source `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`). All 7 cases are `passed`: `test_p2c_g00_qualification_baseline_ancestor`, `test_p2c_01_positive_http_admission_continuity`, `test_p2c_02_admission_deny_prevents_inner_execution`, `test_p2c_03_release_after_successful_execution`, `test_p2c_04_release_after_inner_execution_failure`, `test_p2c_05_identity_and_scope_continuity`, `test_p2c_06_request_tenant_mismatch_skips_execution_seam`.
- The same file holds the PRD-04, PRD-05 and PRD-10 nodes that the row audit cites (`test_afs_prd05_s2b_immediate_strict_reopen_after_close_is_refused`, `c_dim16_01..08`, `asgi_startup_only_after_preconditions`).
- Open: the independent audit that OD-AF-41 ruling 3 requires. This record does not perform it. The EDER-D-0070 register row is outside this record's file set and is not edited here; its closing needs that audit and an edit of the register by the owner of the EDER files.

## 2. FRZ-REG-05: re-pinned counters (COMPAT-X, STATE-X, TENANT-X)

Fact at M3: no record of an independent review of the re-pinned COMPAT-X, STATE-X and TENANT-X counters exists in the tree. This record does not create one. The review must be done by someone other than the author of the re-pin, written to `arch_freeze_program/w7_records/`, and then cited in the FRZ-REG-05 row of `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`.

Counter facts at M3 that the reviewer can check against the stored run results (local run set, exit 0 each):

| Suite | Result at M3 |
| --- | --- |
| COMPAT-X (4 shards) | 60 + 137 + 127 + 46 = 370 passed |
| STATE-X (4 shards) | 135 + 435 + 88 + 90 = 748 passed, 5 skipped (the five Redis nodes `test_r3_r2_q25..q29`: "Redis unavailable for R3-R2 qualification") |
| TENANT-X (1 shard) | 222 passed |
| CONFIG-X (3 shards) | 24 + 43 + 132 = 199 passed |

## 3. FRZ-REG-07: clean-checkout run and environment manifest

Fact at M3: the earlier clean-checkout record in the tree is for `4ca3faaa`, not for M3. The following describes the clean checkout used for the gap runs at M3. It is the manifest facts of that checkout, not a judgement of REG-07.

| Item | Value |
| --- | --- |
| Checkout | separate worktree, branch `afs-w7-m3-evidence-runs`, `git rev-parse HEAD` = `026479a835588a281517cf302e390e6770b725bc`, `git status --short` empty, `git diff --stat` empty |
| OS | Microsoft Windows 11, version 10.0.26300.10251 |
| Python | CPython 3.12.11 (`.venv/pyvenv.cfg`: version_info 3.12; `requires-python = ">=3.12,<3.13"` in `pyproject.toml`) |
| uv | 0.13.4 (recorded in `.venv/pyvenv.cfg`; `uv --version` on the same machine: `uv 0.13.4 (7456b60bc 2026-10-20 x86_64-pc-windows-msvc)`) |
| `uv.lock` sha256 | `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541` (same value for `git show 026479a8:uv.lock` and the file in the checkout) |
| Runs in this checkout | `g_vision` 18 passed, `g_mp4r7` 11 passed, `g_agents` 4 passed, `g_runtime` 41 passed, `g_apps` 61 passed (1 warning), `g_evol_experiments` 25 passed, `g_evol_frz` 22 passed, `g_evol_metrics` 26 passed, `g_evol_gates` 219 passed; all exit 0 |

Not recorded by this manifest: the other M3 shards (`pdcx`, `prod_q`, `state_x` and the rest). Where their logs name a path (21 logs, for example `prod_q_0` and `health`) it is a second worktree at the same M3 commit (`HEAD` = M3; some tracked proof outputs show as modified after the runs); the remaining logs name no path. Runs 50854742120 and 50854187977 succeeded on CI runner checkouts. Neither has a manifest of this form. Procedure state: `_p5_freeze_selection_catalog.py:556` declares the clean-checkout procedure PARTIAL; this record does not change that.

## 4. Run facts cited by the checklist rows at M3

- "ci full" means CI run 50854742120 at M3. No JUnit file of that run is stored here; statements that a test "ran in ci full" rest on the test markers, the shard selection of `unit-tests.yml` and the reported success of the run.
- "M3 local run" means the local run set at M3 (`runs.txt` of the evidence set, all shards exit 0 unless named). Its JUnit files other than the one in section 1 are not committed.
