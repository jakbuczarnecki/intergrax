# AFS-W7-05 M3 documentation closing record (rows PRD-07, REG-05, REG-07 and run facts)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md
Item: AFS-W7-05. Date: 2026-12-21. M3 = `026479a835588a281517cf302e390e6770b725bc`. G2 = `a07699795568a1778e1e7a49528eaccc4d3ee721`.

This record states facts and cites evidence. It changes no requirement, no acceptance criterion and no row status. The independent row audit judges the rows. It does not decide any matter reserved to the Operator (FRZ-DEBT-04, FRZ-SEC-09 part A and the held-path phase stay pending). Update 2026-12-22: FRZ-DEBT-04 and FRZ-SEC-09 part A were ruled by OD-AF-47 rulings 1 and 2 (`docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md`); the held-path phase is not covered by those two rulings.

## 1. FRZ-PRD-07 and EDER-D-0070: the P2-C HTTP admission test at M3

OD-AF-41 ruling 3 sets the closing condition of EDER-D-0070 (OD-HIST03-B): the P2-C HTTP admission test passes at M3, with a committed log or JUnit, plus an independent audit.

- Committed JUnit: [`AFS_W7_05_M3_evidence/prod_q_0.xml`](AFS_W7_05_M3_evidence/prod_q_0.xml), 43442 bytes, sha256 `907a6059c0fa28bceb4377a0d0d63d1dff0a0a29d532989381c76364905a8d2e` (taken from the file as stored; the file is not edited).
- Run: suite `tests/qualification/prod_q` shard 0 of the M3 local run set, clean worktree at M3, exit 0, `233 passed, 1 warning in 276.85s` (pytest summary of the same run; JUnit header: tests=233, failures=0, errors=0, skipped=0, timestamp 2026-12-21T18:23:29+01:00).
- The P2-C class in that file is `tests.qualification.prod_q.test_prod_q_r1_r7_q_p2_c_http_execution_admission` (source `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`). All 7 cases are `passed`: `test_p2c_g00_qualification_baseline_ancestor`, `test_p2c_01_positive_http_admission_continuity`, `test_p2c_02_admission_deny_prevents_inner_execution`, `test_p2c_03_release_after_successful_execution`, `test_p2c_04_release_after_inner_execution_failure`, `test_p2c_05_identity_and_scope_continuity`, `test_p2c_06_request_tenant_mismatch_skips_execution_seam`.
- The same file holds the PRD-04, PRD-05 and PRD-10 nodes that the row audit cites (`test_afs_prd05_s2b_immediate_strict_reopen_after_close_is_refused`, `c_dim16_01..08`, `asgi_startup_only_after_preconditions`).
- Open: the independent audit that OD-AF-41 ruling 3 requires. This record does not perform it. The EDER-D-0070 register row is outside this record's file set and is not edited here; its closing needs that audit and an edit of the register by the owner of the EDER files.

## 2. FRZ-REG-05: re-pinned counters (COMPAT-X, STATE-X, TENANT-X)

Fact at the time of the first writing of this record: no record of an independent review of the re-pinned COMPAT-X, STATE-X and TENANT-X counters existed in the tree. Update 2026-12-21: one is now published, [`REG05_COUNTER_REVIEW_M3.md`](AFS_W7_05_M3_REAUDIT_evidence/REG05_COUNTER_REVIEW_M3.md) (section 2.1 below); this record itself does not create it. The review must be done by someone other than the author of the re-pin, written to `arch_freeze_program/w7_records/`, and then cited in the FRZ-REG-05 row of `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`.

Counter facts at M3 that the reviewer can check against the stored run results (local run set, exit 0 each):

| Suite | Result at M3 |
| --- | --- |
| COMPAT-X (4 shards) | 60 + 137 + 127 + 46 = 370 passed |
| STATE-X (4 shards) | 135 + 435 + 88 + 90 = 748 passed, 5 skipped (the five Redis nodes `test_r3_r2_q25..q29`: "Redis unavailable for R3-R2 qualification") |
| TENANT-X (1 shard) | 222 passed |
| CONFIG-X (3 shards) | 24 + 43 + 132 = 199 passed |

### 2.1 Independent review of the counters (published 2026-12-21)

The review is [`REG05_COUNTER_REVIEW_M3.md`](AFS_W7_05_M3_REAUDIT_evidence/REG05_COUNTER_REVIEW_M3.md) (digest in [`AFS_W7_05_M3_REAUDIT_RECORD.md`](AFS_W7_05_M3_REAUDIT_RECORD.md) section 5). It recomputed TENANT-X (890) by its own AST scan at M3 and at every historic pin, and COMPAT-X (7640 raw candidates, 5510 exclusions, 2130 semantic surfaces) with the repository's own report builder. Its overall result is PASS (scoped). Its limits, carried here: the COMPAT-X recount is not independent of the discovery method; the legacy-projected count 2033 and the REPLAY-X remainder fingerprint were checked only through passing tests; the STATE-X registry was not rediscovered independently; the shard run counts in the table above were not reproduced; CONFIG-X was not reviewed; the author of the re-pin was not established beyond commit authorship.

Correction of wording: STATE-X has no re-pinned numeric constant at M3. The registry that grew is the explicit mechanism classification, 203 entries at `9c7d59f880` to 217 at M3 (14 additions, all resolvable durable stores or ledgers per the review). The table above and earlier text that call STATE-X counters "re-pinned" are read as this classification count.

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

### 3.1 Second worktree manifest (added 2026-12-21)

The second worktree is the sibling worktree `w7-m3final` (detached HEAD) of `w7-m3ev` under the local worktree root. It was read only; it was not changed to read these values.

| Item | Value |
| --- | --- |
| HEAD | `git rev-parse HEAD` = `026479a835588a281517cf302e390e6770b725bc` (= M3) |
| `uv.lock` sha256 | `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541`, equal to the clean checkout and to `git show 026479a8:uv.lock` |
| Environment | `.venv/pyvenv.cfg`: uv 0.13.4, `version_info = 3.12`, the same uv-managed CPython 3.12 home as the clean checkout (the patch level is not stated in that file for this worktree) |
| Shards that ran there | the 21 logs that name its path: `config_x_0`, `config_x_1`, `health`, `invapp`, `mcp_server_x_0`, `mcp_server_x_1`, `prod_q_0`, `prod_q_1`, `rt`, `state_x_2`, `toolloop`, `x_acceptance_agent_os`, `x_e2e_rag`, `x_integration_core`, `x_integration_debug`, `x_integration_memory`, `x_integration_runtime`, `x_qualification_enterprise_campaign`, `x_unit_applications`, `x_unit_debug`, `x_unit_runtime`. 141 other logs name no path; 3 name the clean checkout `w7-m3ev` |
| `git status --short` | five tracked files modified, all under `platform_proofs/scenarios/ai_incident_investigation/output/`: `domain_result.json`, `evidence-resolved.json`, `evidence-unresolved.json`, `report-resolved.html`, `report-unresolved.html` |
| `git diff --stat` | 5 files, 2836 insertions, 3055 deletions; with `--ignore-cr-at-eol`: 121 insertions, 340 deletions (so most of the diff is line endings) |
| Other | an untracked nested baseline worktree `state-x-r1r1-baseline` at `4ed4c01d3c` exists under this worktree |

Are the modified files run outputs? They are the proof outputs of the `ai_incident_investigation` platform proof scenario (evidence, report and domain result files). I did not identify which run rewrote them, and no record shows the state of the worktree before the runs. Are they an input to a test? A search of `tests/` and `scripts/` for the tracked paths found no reader (the readers found, `test_canonical_reproduction.py` and the proof artifact verifier test, read files under `.artifacts/proof`, which the canonical reproduction command writes); the paths appear in the document `IIAC_GLOBAL_AUTHORITY_IMPACT_MATRIX.json`. The shards `x_unit_platform_proofs` and `x_integration_platform_proofs` that run the scenario's tests name no worktree path.

CI runs on clean runner checkouts at M3: ci full run `50854742120` (success, `headSha` = M3) ran the `gate-tests-shard` jobs `runtime`, `applications`, `integrations`, `governance-quality`, `rest` and the three `runtime-qual-*` shards, and `gate-tests`, `gate-closeout`. The nightly audit run `50854187977` (success, `headSha` = M3) ran `ent-audit-nightly` only. The CI shard partition differs from the local named runs, so the CI runs cover the same test families only in aggregate; the mapping of each local shard to a CI shard is not established here and the PARTIAL declaration in `_p5_freeze_selection_catalog.py:556` is not changed.

## 4. Run facts cited by the checklist rows at M3

- "ci full" means CI run 50854742120 at M3. No JUnit file of that run is stored here; statements that a test "ran in ci full" rest on the test markers, the shard selection of `unit-tests.yml` and the reported success of the run.
- "M3 local run" means the local run set at M3 (`runs.txt` of the evidence set, all shards exit 0 unless named). Its JUnit files other than the one in section 1 are not committed.
