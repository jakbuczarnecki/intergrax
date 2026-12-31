# W7 row verdicts: carry-forward from T3 to T4 (addendum)

Recorded from the independent row auditor's reply (item AFS-W7-05-P311).

- **Item:** AFS-W7-05-P311. I worked read-only as an independent auditor, implemented nothing and ran no tests.
- **T3:** `ef79ae447d20f71099aea0a045c25c93f777cbe8`
- **T4:** `277d417a70050850833c078bab1818be92d36145`
- **G2:** `75879377930b61c29c420ae3ab7aad2db47abc4e`
- **Rule applied:** specification section 1.8a, rules 2 and 4.
- **Scope:** this addendum changes no row status. It decides nothing about ENTRY, admission or CLOSED.

**Verdict files** are at `docs/project/maintainers/qualification/arch_freeze_program/w7_records/rows_m3_ef79ae44/WP_<X>_ROW_VERDICTS.md`: C@78248d97e6, D1@06863f33b8, D2@09931a67a5, E@718d0d3c7e, F@3c10ba4ffa, G@8c83255299, H@a3a5719e46, I@fd822bff1d, J@30f93dea59, K@8f7303126b, L@0c42ed2866.

## 1. Counts

| Item | Count |
|---|---|
| Rows / families | 225 / 26 |
| **CARRIES** | **200** |
| **RE-RULE** | **25** |

| T3 verdict | Rows | CARRIES | RE-RULE |
|---|---|---|---|
| PASS (plain) | 190 | 183 | 7 |
| PASS (A) | 15 | 15 | 0 |
| PASS (scoped: EVOL-07, FRZ-11) | 2 | 2 | 0 |
| EXCLUDED | 5 | 0 | 5 |
| RESIDUAL | 1 | 0 | 1 |
| FAIL | 2 | 0 | 2 |
| NOT DETERMINABLE | 5 | 0 | 5 |
| No verdict (W8 set) | 5 | 0 | 5 |

EXCLUDED and RESIDUAL rows are listed as RE-RULE only because the brief sends every non-PASS row there. Most need a restatement, not new evidence.

| Family | Rows | CARRIES | RE-RULE |
|---|---|---|---|
| AUD | 10 | 8 | 2 (05, 10) |
| BND | 6 | 6 | 0 |
| CFG | 8 | 8 | 0 |
| CMP | 8 | 8 | 0 |
| CTL | 12 | 12 | 0 |
| CTR | 6 | 6 | 0 |
| DEBT | 6 | 4 | 2 (02, 04) |
| DOC | 6 | 2 | 4 (01, 02, 04, 06) |
| EVOL | 10 | 10 | 0 |
| EXE | 7 | 7 | 0 |
| FRZ | 13 | 5 (05, 06, 07, 08, 11) | 8 (01, 02, 03, 04, 09, 10, 12, 13) |
| GOV | 10 | 10 | 0 |
| HRN | 8 | 6 | 2 (02, 08) |
| OBS | 7 | 7 | 0 |
| OWN | 5 | 5 | 0 |
| PLG | 8 | 6 | 2 (02, 08) |
| PRD | 12 | 10 | 2 (01, 02) |
| REC | 10 | 10 | 0 |
| REG | 10 | 8 | 2 (05, 07) |
| REL | 11 | 11 | 0 |
| RPL | 4 | 4 | 0 |
| SEC | 10 | 9 | 1 (05) |
| STA | 8 | 8 | 0 |
| TEN | 12 | 12 | 0 |
| TRC | 12 | 12 | 0 |
| TYP | 6 | 6 | 0 |

G-24 is an item inside AFS-W7-07, not a row. It is outside the 225 and also needs re-ruling.

## 2. The change between T3 and T4

`git diff --name-only ef79ae447d 277d417a70` lists 64 paths, and I treated all of them as changed inputs:

- **Tests (4 paths):**
  - `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`
  - `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py`
  - `tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py`
  - `tests/qualification/prod_q/test_prod_q_p0_integrity.py`
- **Documents and records (60 paths):** 25 documents outside the qualification folder and 35 records inside it.
- **Not touched:** `intergrax`, `agents`, `applications`, `scripts`, `.github`, `pyproject.toml`, `uv.lock`, `tests/unit`, the enterprise debt register, the PDC registers, and the four freeze manifests.

### Evidence that already exists for T4

| Evidence | SHA tested | Relation to T4 |
|---|---|---|
| Push runs, all success: 51983167658 (manifest drift), 51983167884 (boundary-gates), 51983167943 (held-path freeze), 51983167850 (debt register), 51983167953 (ci-smoke, governance-fast, governance-policy-pin, adas-tests, evol-x-b4-preflight) | T4 | exact |
| Run 51979871987: `compat_x` 435 passed; `tests/unit/docs` 469 passed; `prod_q` d7 file 5 x 37 passed | `db4ad6f205` (printed in the job log) | No difference outside `docs/`. The 20 differing `docs/` paths are SCENARIO_FACTORY/SFX files and the campaign specification. |
| Run 51969581397: 30 `tests/qualification` directories, 42 failed nodes. `compat_x` 435, `qual_x` 98, `config_x` 199 and `control_planes` 79 passed; `state_x` 747 passed, 6 skipped. | `d3fd1274c9` (printed in the job log) | Outside `docs/`, only `test_prod_q_p0_integrity.py` differs. |
| EBH-7 L3 replay 51984358924: 760 passed, 9 skipped (figures from the T4 red-set addendum) | `TEST_EXECUTION_SHA` = T4 | Replay head `2dc968f62b` differs from T4 only in ladder and EBH-7 records. |

No ENT-AUDIT-X run at T4 exists. The latest is 51926915465, at T3.

## 3. RE-RULE rows

"OD-AF-82" below means what that decision settles by its own text. It is recorded only, and applied to no row yet.

### 3.1 Rows without a PASS at T3

| Row | T3 verdict | Reason | Evidence still needed at T4 | Does OD-AF-82 alone settle it? |
|---|---|---|---|---|
| FRZ-DOC-01 | FAIL | The documents carrying all eight listed facts changed. | An independent re-read of the eight facts at T4. My search finds the listed names gone from current-state text, and the main replacement symbols I looked up exist. Judge one possible residue: `docs/project/architecture/satellites/LLM_ADAPTERS_routing_failover.md:253` says `profile.create_adapter_with_failover()`. That is a function of the module `profile.py`, not a method of `LLMProfile`. WP-J calls its own list a lower bound and asks for a symbol check or a decision on the residue. | No. Point 11 covers only dated ADR entries (for example ADR-FLOW-001, ADR-FLOW-004). |
| FRZ-DOC-06 | EXCLUDED (X-1) | Not a PASS | None; restate the exclusion. | Yes for the exclusion (point 2). It is not a PASS. |
| FRZ-DEBT-02 | EXCLUDED (X-1) | Not a PASS | None; restate the exclusion. | Yes for the exclusion (point 2). It is not a PASS. |
| FRZ-DEBT-04 | NOT DETERMINABLE | `EDER-D-0569` still reads `TRIAGE_PENDING` on `development`. The B6 record WP-I relied on is bound to T3. | (a) An independent B6 verdict record at T4 over run 51984358924. (b) The register row closed. (c) `check_enterprise_debt_register.py` and `eder_freeze_counters.py --check` both exiting 0. (d) `EX-D6-05` / `F-D6-10` recorded per the decision. | Partly. Point 4 settles only `PDC-D6-R024`; points 8 and 9 settle D-0170, D-0172 and D-0173. None names D-0569. |
| FRZ-HRN-02 | NOT DETERMINABLE | No A-Z scorecard names T3 or T4; the last is bound to `9d91c8120c`. | The section specified in WP-E section 7, written for T4 in `AFS_W7_D1_HARNESS_FINAL_RECORDS.md`: 26 rows, a behaviour check of the 374 changed product files, and run references with proof they apply to T4. | No (named "evidence only"). |
| FRZ-HRN-08 | NOT DETERMINABLE | Rests on the HRN-02 scorecard. | The PARTIAL/GAP/TARGET reading (WP-E section 7.5) at T4, giving the authority for each limit. | No. Point 3 settles the two NOT_WIRED points and ten NOT_COMPOSED entries as RESIDUAL. The rest of the reading remains. |
| FRZ-SEC-05 | NOT DETERMINABLE | No AW-7C PHYSQ replay was made. | One root run of `tests/integration/runtime/sandbox/reference_substrate/test_reference_physical_egress_qualification.py` on a GitHub Ubuntu runner, on T4 product and test content. Already authorised by OD-AF-41 ruling 7. | No (evidence only). |
| FRZ-REG-05 | FAIL | Three changed test paths are the stale inventory itself. | No new run is needed: 51979871987 is green on content identical to T4. The new pins (raw 7640, exclusions 5507, remainder 7639, fingerprint `9f3d067b...`) equal WP-K's own recount at T3. Still needed: an independent check of the one-by-one attribution in `repin_pdc_x_p7_delta.json`, then a ruling. | No (evidence only). |
| FRZ-REG-07 | NOT DETERMINABLE | No clean-checkout delta run exists; the changed `compat_x` and `prod_q` test files are in its scope. | The WP-K section 2b command with T4 as the end point, from a clean checkout, with its manifest. Run 51969581397 does not replace it (section 6, point 3). | No (evidence only). |
| FRZ-PLG-02 | EXCLUDED (X-3) | Not a PASS | None; record the wording. | Yes. Point 6 gives "N/A WITH EVIDENCE". |
| FRZ-PLG-08 | RESIDUAL (UPGRADE part) | `PLATFORM_PLUGINS.md` changed: line 30 now holds the Q-RW-19 exception, the closing action WP-J asked for. | Re-rule on that text. Q-RW-19 requires a reopen condition; the text says only "UPGRADE stays raised until built". The auditor must say whether that is enough. The UPGRADE part cannot become PASS or N/A. | No. The row is not named. |
| FRZ-PRD-01, FRZ-PRD-02 | EXCLUDED (X-1) | Not a PASS | None; restate on OD-AF-18. | No. Neither row is named; the basis is OD-AF-18. |
| FRZ-FRZ-01, 02, 09, 10, 13 | No verdict (W8 set) | There is nothing to carry. | A ruling in W8-03. | No. Point 13 only says who rules and who ratifies. |

### 3.2 Rows with a PASS at T3 that do not carry

| Row | Changed path or missing evidence | Evidence needed at T4 | OD-AF-82 |
|---|---|---|---|
| FRZ-DOC-02 | Fifteen architecture documents changed, including the cited `NEXUS_EXECUTION_FLOW.md`. | A read of the document diff for conflicting authority. The cited area around line 827 is identical. A short check. | No |
| FRZ-DOC-04 | The cited `AGENT_CREATION_GUIDE.md` changed. | Confirm that the guide still names no absent boundary-gate script. The gate and drift runs at T4 are green. A short check. | No |
| FRZ-AUD-05 | Exact-SHA criterion: all three SHA fields of run 51926915465 equal T3. | An ENT-AUDIT-X FULL run whose three SHA fields equal T4. | No |
| FRZ-AUD-10 | Live-setting criterion: the ruleset was read for T3. | A fresh read of the repository rulesets. The required checks are already green at T4. | No |
| FRZ-FRZ-03 | The known-red register (both files) changed. | A re-read of the register and the red set at T4. The T4 red-set addendum says KR-31 reads FIXED with 0 reds, which is untrue for 3 nodes, and that KR-31 must not be cited as green evidence. | Procedure only (point 13) |
| FRZ-FRZ-04 | `ARCH_FREEZE_SHA_LADDER.md` changed. At T4 and on `development` its FCS, M3 and certification rows still pin T3. | The ladder re-pinned to T4 and `arch_freeze_ladder_check.py --require G2,R,FCS,M3` clean. | Procedure only (point 13) |
| FRZ-FRZ-12 | Requires the full audit on the exact freeze SHA. | The same ENT-AUDIT-X FULL run at T4. The push runs at T4 are already green. | Procedure only (point 13) |

### 3.3 G-24 (item, not a row)

- **T3 verdict:** NOT DETERMINABLE. Changed `compat_x` files are inputs.
- **Needed:** one single-process run of `tests/qualification/compat_x` together with `tests/contract/core` at T4. The green separate `compat_x` run does not prove order independence.
- **OD-AF-82:** evidence only, so not settled.

### 3.4 The eight rows named in the brief

- All eight are confirmed as needing re-ruling.
- **Corrections:** G-24 is an item, not a row. REG-05 needs no further test run, only the attribution review.
- **Additional PASS rows:** DOC-02, DOC-04, AUD-05, AUD-10, FRZ-FRZ-03, FRZ-FRZ-04, FRZ-FRZ-12.

## 4. Basis for the 200 CARRIES rows

**Common basis.** The inputs named by these verdicts are product code, scripts, workflows, the lock file, unit tests and qualification tests. All are identical at T3 and T4, apart from the four test paths handled below.

| Group | Rows | Inputs checked and result |
|---|---|---|
| A. Product, unit and qualification evidence | EXE 7, GOV 10, REC 10, STA 8, TRC 12, TEN 12, CTL 12, CFG 8, OBS 7, REL 11, BND 6, TYP 6, RPL 4, SEC 9, PRD 03-12, PLG 01 and 03-07 | No changed path is cited. The only qualification test files that changed are in `compat_x` and `prod_q`; no row cites the changed `prod_q` file. `PLATFORM_FOUNDATION.md` and the PRD-12 recovery procedure are unchanged. |
| B. COMPAT-X | CMP 8 | The eleven cited files do not import the changed module or fixture; only other `compat_x` files do. `compat_x` is also green on T4-identical content. |
| C. EVOL-X | EVOL 10 | Its adjacent-regression list uses only `inventory_gates` and `versioning_r1_gates`, both unaffected. The evol-x preflight is green at T4. |
| D. QUAL-X | REG 01-04, 06, 08-10 | The catalogs name other `prod_q` files, not the changed one. The three `harness_01` nodes I saw in the rollup catalog are in `test_harness_01_gates.py`, which does not import the document detector. |
| E. Drift check reads the changed ladder | OWN 5, DOC-03, DOC-05, CTR-04, FRZ-FRZ-05 to 08 | The G2 value and manifests are unchanged, and the drift check is green at exactly T4 (51983167658). For CTR-04, the cited lines `AGENT_CONTRACTS_AND_ASSEMBLY.md:213-218` are identical. |
| F. Other contracts | CTR 01, 02, 03, 05, 06 | CI and code reads only; unchanged. |
| G. Harness rows citing the whole `harness_01` directory | HRN 01, 03, 04 (05, 06 and 07 as in group A) | One test file scans two changed guides for `intergrax.runtime.nexus` imports. The added imports I read are only from `intergrax.integrations...` and `intergrax.llm_adapters...`, so the result is equivalent. |
| H. Debt | DEBT 01, 03, 05, 06 | The registers are unchanged. DEBT-05's closing run included `rp4_pin_negatives` with 4 failures, which the verdict excludes from its basis. Those nodes are now green. |
| I. Audit runner | AUD 01-04, 06-09, FRZ-FRZ-11 | Runner code, check manifest, `ent_audit_x` tests and workflows are identical. These rows judge runner properties, not a SHA. |

**Points for the reader:**

- **Equivalence, not untouched inputs:** groups E, G, H (DEBT-05) and I carry by demonstrated equivalence. A stricter reading would confirm group G with one run of `tests/qualification/harness_01/test_harness_01_public_authoring_surfaces.py`. The ENT run needed for AUD-05 also confirms group I.
- **FRZ-FRZ-08:** OD-AF-82 point 5 also accepts EX-L-04 and EX-L-14 as documented exceptions.
- **FRZ-FRZ-05 to 08 and 11:** these carry as W7 inputs only. Under point 13 the final ruling is made in W8-03.

## 5. Consistency of the verdict files

- **Row set:** 225 rows in 26 families, equal to the checklist at T4 per family. There are no duplicates, no gaps, and no row judged in two files.
- **Rows without a verdict:** 220 of the 225 have one. WP-F lists the other five as the W8 set.
- **Extra entries outside the 225:** G-24 in WP-H and eight KR rows in WP-K.

## 6. Discrepancies found

1. **Wrong SHA in the T4 red-set addendum.** `AFS_W7_05_T4_RED_SET_ADDENDUM.md` on `development` gives run 51969581397 the head `7c5f48951a`. The workflow checks out a branch tip, and the log shows the tested SHA was `d3fd1274c9`. The addendum should name the tested SHA. For run 51979871987 it does so correctly, although GitHub shows head `8e2b8dc873`.
2. **`compat_x` was already green in run 51969581397** (435 passed), because the repair is part of `d3fd1274c9`.
3. **Run 51969581397 cannot close REG-07.** It has failures, and it covers only 30 qualification directories. The delta since `026479a835` includes 443 files in `tests/unit`, 36 in `tests/integration`, and files in `tests/system`, `tests/acceptance`, `tests/e2e`, `tenant_x`, `trace_x`, `ebh_5`, `ent_audit_x` and `harness_01`.
4. **HRN-01 has a stated reservation.** WP-E notes that a stricter reader would rate it NOT DETERMINABLE until a record names the final SHA. The HRN-02 section would close that too.

## 7. What I did not verify

- I ran no tests, checkers or manifest scripts. Pass counts come from CI logs or existing records.
- I did not check the one-by-one attribution in the COMPAT-X re-pin, and I did not fully re-read the documents for DOC-01, DOC-02 or DOC-04.
- I did not re-audit any T3 verdict. An error in a T3 verdict would carry over unnoticed.
- I read the job logs of runs 51969581397 and 51979871987 only for the tested SHA and pass totals. I did not open the JUnit files.
- I found no B6 verdict record for T4 by file name on `development` at `0a0aa8b09d`; one may exist under another name or on a branch.
- I did not trace every document read by the 91 ENT-AUDIT checks.

DONE: 225 rows decided (200 CARRIES, 25 RE-RULE), plus item G-24, which needs re-ruling.
