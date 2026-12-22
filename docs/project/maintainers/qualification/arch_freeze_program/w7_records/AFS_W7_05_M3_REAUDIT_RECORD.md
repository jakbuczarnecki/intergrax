# AFS-W7-05: row re-audit at M3, published record

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W7-05). Date: 2026-12-21.

M3 = `026479a835588a281517cf302e390e6770b725bc`. G2 = `a07699795568a1778e1e7a49528eaccc4d3ee721`. Code and tests were read at M3; the documents were read at the development tip named in each verdict file.

This record publishes the independent re-audit of the rows that the first audit left as GAP. It changes no requirement, no acceptance criterion, no FRZ row status and no exception status, and it does not edit the EDER register. A verdict below is the auditor's reading of the evidence; a row status moves only by the owner's step. Class-O matters (FRZ-DEBT-04, FRZ-SEC-09 part A, the held-path phase, the INV-27 residual) are open and are not decided here. Update 2026-12-22: the Operator ruled on FRZ-DEBT-04, FRZ-SEC-09 part A and the INV-27 residual (OD-AF-47, section 8); the verdicts and counts below are the auditors' and are unchanged.

## 1. Auditors and independence

| Verdict file (published) | Auditor | Rows | Result |
|---|---|---|---|
| [`RE_A_ROW_REAUDIT_VERDICT_M3.md`](AFS_W7_05_M3_REAUDIT_evidence/RE_A_ROW_REAUDIT_VERDICT_M3.md) | `a5fe815986778323a` | 14 | 14 PASS |
| [`RE_B_ROW_REAUDIT_VERDICT_M3.md`](AFS_W7_05_M3_REAUDIT_evidence/RE_B_ROW_REAUDIT_VERDICT_M3.md) | `a6426427c9b0a9156` | 21 | 9 PASS (PRD-12 part A included), 12 GAP; after the confirmation of section 7: 15 PASS, 6 GAP |
| [`RE_C_ROW_REAUDIT_VERDICT_M3.md`](AFS_W7_05_M3_REAUDIT_evidence/RE_C_ROW_REAUDIT_VERDICT_M3.md) | `a2158fc02b92ab518` | 20 | 20 PASS |
| [`RE_D_ROW_REAUDIT_VERDICT_M3.md`](AFS_W7_05_M3_REAUDIT_evidence/RE_D_ROW_REAUDIT_VERDICT_M3.md) | `a7784bc3ad74e4e07` | 21 | 12 PASS, 9 GAP |

The four auditors audited read-only and wrote none of the audited documents. The verdict files are published as the auditors wrote them, with local absolute paths, a local work-folder name and a tool-role label removed (digests in section 5); the evidence file names they cite (for example `gap_runs.txt`, `ctrl_x_0.xml`) are local run files whose digests are in [`AFS_W7_05_M3_RUN_INDEX.md`](AFS_W7_05_M3_RUN_INDEX.md).

## 2. Rows, verdicts and open reasons

Rows with a PASS verdict (61 of 76 after the confirmation of section 7; 55 at the first publication of this record; evidence is in the verdict file named):

- RE_A (14 rows, all PASS): FRZ-STA-06, FRZ-REC-09, FRZ-CFG-02, FRZ-CFG-04, FRZ-CFG-06, FRZ-CFG-08, FRZ-EXE-01, FRZ-EXE-02, FRZ-EXE-06, FRZ-GOV-02, FRZ-GOV-04, FRZ-GOV-05, FRZ-GOV-06, FRZ-GOV-07. Evidence: the gap runs `g_vision` 18, `g_mp4r7` 11, `g_runtime` 41, `g_apps` 61 (0 failed or skipped), `x_unit_applications`, `state_x_0..3`, CI full run 50854742120.
- RE_B (15: 9 at the re-audit, 6 confirmed in section 7): FRZ-TEN-10, FRZ-CTL-06, 07, 09, 11, 12 (the six confirmed in section 7), FRZ-HRN-03, HRN-04, HRN-05, HRN-06, HRN-07, HRN-08, FRZ-TEN-01, FRZ-PRD-06, FRZ-PRD-12 (part A).
- RE_C (20): FRZ-EVOL-01, 02, 03, 04, 05, 07, 08, 09, 10; FRZ-AUD-08, 09, 10; FRZ-FRZ-03, 04, 05, 06, 07, 08, 11, 12.
- RE_D (12): FRZ-REL-04, 06, 08, 09, 10, 11; FRZ-SEC-02, 03, 10; FRZ-DOC-04, FRZ-OWN-01, FRZ-PLG-05.

Rows still GAP (15 after the confirmation of section 7; 21 at the first publication of this record), with the open reason and gap class (E evidence, P publication or register step, O Operator question, D-IN document edit):

| Row | Class | Open reason |
|---|---|---|
| FRZ-HRN-01 | O, P | (stays GAP after the confirmation of section 7) INV-27 is not covered as a whole: three absence paths have no test node (an unanswered request with no timeout, an abandoned or cancelled request, any path other than the UAEP tool path and the scheduler). The question is whether the Operator accepts that residual for the freeze, as OD-AF-42 ruling 9 did for INV-30, or tests are added. P: register corrections for EX-D1-05, EX-D1-06 and INV-15. A probe for the three paths is being run; its result is not part of this record |
| FRZ-HRN-02 | O, D-IN | (stays GAP after the confirmation of section 7; class O because row O of the A-Z scorecard is the INV-27 residual) records section 5.1 rows D, J, Q, W, X, Y and the checklist cell are updated (D-IN done); the row depends on the HRN-01 question |
| FRZ-PRD-07 | P | closure of EDER-D-0070 |
| FRZ-PRD-08 | P | W7-17 residual acceptance (EDER-D-0364, D-0296, D-0344); see the W7-17 record section 5 |
| FRZ-REG-05 | D-IN, E | D-IN done: the independent counter review is published and cited (section 4). E: `test_ebh5_rpl_f_matrix_matches_registry` (PDC-D3-R024) is in no local M3 JUnit and rests on CI full run 50854742120 |
| FRZ-REG-07 | D-IN | D-IN done: the manifest covers the second worktree (section 4). A delta clean-checkout run at the freeze SHA is not done; the procedure is declared PARTIAL |
| FRZ-REL-03, REL-05, SEC-04 | P | W7-17 residual acceptance (EDER-D-0364, D-0344); the legacy CREATE in-scope blocker |
| FRZ-SEC-05 | E | the AW-7C PHYSQ replay as root on Ubuntu (OD-AF-41 ruling 7) is not run |
| FRZ-SEC-08 | D-IN | done: the checklist cell now maps PDC-D8-R006 and PDC-D8-R010 |
| FRZ-SEC-09 | O, D-IN | part A (the FRZ-SEC-09 question) is open for the Operator. D-IN done: the final M3 gate nodes are in the cell |
| FRZ-DEBT-01 | P | EDER closings D-0010, D-0218, D-0567, D-0568, D-0569, D-0571 and the D-0024 marker are not published (the counters tool exits 1, UNDISPOSED 6) |
| FRZ-DEBT-04 | P, O | the same closings; 15 partial items, question open for the Operator |
| FRZ-DEBT-05 | O, P, D-IN | the fired-exceptions question is open; register corrections are open. D-IN: the two stale facts of the R14 record (l.23 and l.51) were already corrected by the "Correction of fact" section of `AFS_W7_D2_02_R14_PER_ENTRY_SCOPE_RECORD.md`, so no edit is made here |

Counts check (after the confirmation of section 7): RE_B 6 GAP (HRN-01, HRN-02, PRD-07, PRD-08, REG-05, REG-07) plus RE_D 9 GAP (REL-03, REL-05, SEC-04, SEC-05, SEC-08, SEC-09, DEBT-01, DEBT-04, DEBT-05) = 15; 61 PASS + 15 GAP = 76. At the first publication the count was RE_B 12 GAP (CTL x5, HRN-01, HRN-02, TEN-10, PRD-07, PRD-08, REG-05, REG-07) plus RE_D 9 = 21, with 55 PASS. Critical gaps (class T, D-OUT, C) in all verdicts: none. New O from RE_B: the INV-27 residual. New conditional O from RE_D: EDER-D-0296 (see the W7-17 record section 5).

Claims the auditors found unsupported, and what this package did about each:

- Scorecard row O "ENTERPRISE QUALIFIED" and "INV-27 PASS" without limit: the certification row of the earlier baseline now carries the limit; the records row O was already corrected.
- REL-04 label "TOOL-LIFE-X" on `mcp_server_x` nodes: corrected in the checklist cell.
- SEC-08 map without PDC-D8-R006 and R010: appended.
- R14 record l.23 and l.51: already corrected before this package.
- RE_C claims 1, 2, 6, 7 (R6 owner list `MEMORY.md:256` to `:76,102`; FRZ-AUD-10 label; ladder column header; re-issue record sentence about FREEZE run 2): applied.
- RE_C claims 4 and 5 (matrix Appendix A `matrix_status` and the `ownership_manifest.json` text): not applied. The matrix is not in this package's scope and the manifest is FINAL and drift-gated.

## 3. TEN-10 at M3

Two runs in a clean checkout at M3 (`sha=026479a835588a281517cf302e390e6770b725bc`, clean checkout `w7-m3ev`), explicit test paths, JUnit written, exit code kept ([`ten10_runs.txt`](AFS_W7_05_M3_REAUDIT_evidence/ten10_runs.txt)):

| Run | Test file | Exit | Result |
|---|---|---|---|
| `t_ten10_detector` | `tests/unit/architecture/test_nt_ten_10_3_default_tenant_detector.py` | 0 | 4 passed in 12.56s |
| `t_ten10_mcp` | `tests/unit/applications/test_rw_tenant_mcp_client_asserted_tenant.py` | 0 | 5 passed, 1 warning, in 5.65s (includes `test_ten_07d_assertion_branch_refused_when_fails_closed`) |

The first audit's TEN command had omitted the NT-TEN-10-2 file; it is run here. NT-TEN-10-1 (`test_nt_ten_10_missing_or_invalid_tenant_must_not_silently_become_global_scope`) was already green in the `g_apps` run.

What this states: the evidence now exists for FRZ-TEN-10 and for the tenant clause of FRZ-CTL-06, 07, 09, 11 and 12. What it does not state: that any of these rows passes. The auditor `a6426427c9b0a9156` is asked to confirm afterwards.

Redaction: the JUnit files carry the machine name in the `hostname` attribute. In every file published by this package, the value of `hostname` is replaced by `redacted`. Section 5 gives the sha256 of the published (redacted) file and, marked local, of the original; the originals stay in the local run folder and are not published.

## 4. FRZ-REG-05 and FRZ-REG-07

- FRZ-REG-05: the independent counter review is published as [`REG05_COUNTER_REVIEW_M3.md`](AFS_W7_05_M3_REAUDIT_evidence/REG05_COUNTER_REVIEW_M3.md). Result PASS (scoped): TENANT-X 890, COMPAT-X 7640 raw, 5510 exclusions, 2130 semantic surfaces, STATE-X 217 explicit mechanism classifications; 196 passed, 1 skipped in the reviewer's targeted run. Limits are the reviewer's: the COMPAT-X discovery method and the legacy-projected count 2033 were not independently recomputed; the STATE-X registry was not rediscovered; the shard run counts of the closing record were not reproduced; CONFIG-X was not reviewed; the author of the re-pin was not established beyond commit authorship (one git user). STATE-X has no re-pinned numeric constant at M3: the growth is the classification registry, 203 to 217. The closing record section 2.1 and the checklist cell carry this.
- FRZ-REG-07: the environment manifest is extended to the second worktree in [`AFS_W7_05_M3_ROW_CLOSING_RECORD.md`](AFS_W7_05_M3_ROW_CLOSING_RECORD.md) section 3.1 (shards that ran there, HEAD, `uv.lock` hash, five modified tracked files, the diff statistics, the CI runs on clean runner checkouts and their limit). The modified files are scenario proof outputs; I found no test or script that reads them.

## 5. Published evidence files and digests

Published digest = sha256 of the file in this repository. Original digest = sha256 of the file as it exists in the local run folder (local; not published). The verdict and review files differ from their originals only by the removal of local absolute paths, a local work-folder name and a tool-role label (REG05 and W7-17 files); the RE_A to RE_D files and `ten10_runs.txt` are byte-identical to the originals. The two JUnit files differ from their originals only by `hostname="redacted"`.

| File (in `AFS_W7_05_M3_REAUDIT_evidence/`) | Published sha256 | Original sha256 (local) |
|---|---|---|
| `RE_A_ROW_REAUDIT_VERDICT_M3.md` | `33f16cf940305a7aa863e16f17512dfa68a1706c499ec9857db1ce5d753549bc` | same |
| `RE_B_ROW_REAUDIT_VERDICT_M3.md` | `f81796598df549090f64416ddea195d571b879e1640700d895aed25997667e37` | same |
| `RE_C_ROW_REAUDIT_VERDICT_M3.md` | `19972b28de322b64894e549b3a1666681ff2c4667f529ad410e4b91318add05f` | same |
| `RE_D_ROW_REAUDIT_VERDICT_M3.md` | `78dcf4c0c6232704ae5b1adc639501edf2636353084bd4d8d7a6d6d8ddc5cbb4` | same |
| `REG05_COUNTER_REVIEW_M3.md` | `750e76c4d4966a53f69e2963e40615a0e5387b7fd1625d2ed73b8cefe21caebe` | `bcfdd99382d33d13ff54199ca38ee51e9e7cf9a0e95cb9b0adae35202c000466` |
| `W7_17_RESIDUAL_ACCEPTANCE_REVIEW_M3.md` | `2dc99339214a0a318299bbc99c6fcd8eed6ceeadb2ceabe632685c1a0d38b588` | `d6f757d9af23e0d7ffbb25d7620ffa9ea397ee8df80e04467e91fddbcaf05802` |
| `RE_B_CONFIRMATION_M3.md` (section 7) | `cbdf121238213cb9e1328b5450627ee3617a7cae2a95677761d7cfd4358317db` | `08376081bcf43bc709ffe7462c24383ae3a365dcb24140fd19f63e4b284e84b7` |
| `ten10_runs.txt` | `e5656b25aaf20f4d77f3eb4f71708726380b3efbe300b4869bfbdf2a2acd3118` | same |
| `t_ten10_detector.xml` (hostname redacted) | `f98a1fa2948cc18543edb5addfa97e7c2ce0d828d49c2ca296a7b38ca4df0511` | `1621a9432102299d8aa3ecd592b46c661cfdf2a806338e7af66458d28ad5072c` |
| `t_ten10_mcp.xml` (hostname redacted) | `f3bcae93652779b2accfa2e3fec3f7ccc7247186331b102d581621b35adef5b3` | `8d2bec9bde537fa248da48ea833cae3fa6a2867907118e111d8fbcf2fb84ace2` |

The REG-05 reviewer's own work files (scripts, JUnit, logs) are not published. The clean-checkout logs of the two TEN-10 runs are not published (they name local paths); the pytest result lines are in `ten10_runs.txt`.

Files published earlier that still carry a real `hostname` value (listed only; not changed by this package):

- From the harness and checklist work merged earlier in this program: `arch_freeze_program/w7_records/AFS_W7_05_M3_evidence/prod_q_0.xml`.
- From the B6 verdict: `arch_freeze_program/w7_records/AFS_W7_02_B6_M3_evidence/junit.xml`.
- `AFS_W7_04_evidence/PT_VBN_INDEPENDENT_VERDICT_M3.md` and the other published verdict texts carry no `hostname` attribute.
- 119 further JUnit files published before this program (under `enterprise_campaign/`, `enterprise_quality_oversight/` and `iiac_evidence/`) carry the same machine name.

A file-level count with `grep -rlE 'hostname="[^"]+"' docs` over the tree before this package: 121 files, all with the same value.

## 6. Edits made by this package

Documents only, all under `docs/project/maintainers/qualification/`: this record and its evidence folder; `AFS_W7_D1_HARNESS_FINAL_RECORDS.md` (5.1 rows D, J, Q, W, X, Y); the checklist cells FRZ-HRN-01, HRN-02, REC-09, AUD-10, SEC-08, SEC-09, REL-04, REL-06, REL-10, GOV-06, TEN-10, CTL-06, 07, 09, 11, 12, REG-05, REG-07; `AFS_W7_05_M3_ROW_CLOSING_RECORD.md` (2.1 and 3.1); `AFS_W7_D1_CTL_OWNER_AND_TEN_TIEINS.md`; `HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md` (INV-27 row of the earlier baseline); `AFS_W7_08_R6_SEMANTIC_OWNER_LIST.md`; `ARCH_FREEZE_SHA_LADDER.md`; `AFS_W7_05_FRZ11_AUDIT_REISSUE_RECORD.md`; `AFS_W7_17_RESIDUAL_QUALIFICATION_RECORD.md` (section 5 and the D-0344 and D-0364 wording).

## 7. Confirmation after the re-audit

The auditor `a6426427c9b0a9156` (RE_B) confirmed the eight rows that waited on the TEN-10 evidence of section 3 and on the document edits, at M3 `026479a835588a281517cf302e390e6770b725bc`, read-only, at development `0fd6499582`. The confirmation is published as [`RE_B_CONFIRMATION_M3.md`](AFS_W7_05_M3_REAUDIT_evidence/RE_B_CONFIRMATION_M3.md) (published as written, with the name of the auditor's local work folder removed; digests in section 5). Verdict: 6 PASS, 2 GAP.

| Row | Verdict | Reason (from the confirmation) |
|---|---|---|
| FRZ-TEN-10 | PASS | NT-TEN-10-1 passed in the `g_apps` run; NT-TEN-10-2 passed in `t_ten10_mcp.xml` (5 passed, exit 0); NT-TEN-10-3 passed in the detector file (4 passed, no skip). Clean checkout at M3 |
| FRZ-CTL-06, 07, 09, 11 | PASS | the CX replay passed (79); the only open dependency was TEN-10, now run; TEN-11 and TEN-12 pass at M3; the tie-in document section 2 is updated |
| FRZ-CTL-12 | PASS | the same, plus the four `g_agents` UAEP posture cases |
| FRZ-HRN-01 | GAP, class O | the INV-27 residual stays an Operator question. The probes are scratch files, not test nodes in `tests/`; they show no defect but create no node. Register corrections for EX-D1-05, EX-D1-06 and INV-15 (class P) also remain |
| FRZ-HRN-02 | GAP, class O | the document edits are done; row O of the A-Z scorecard is the same INV-27 residual, so the row closes with the HRN-01 decision |

Counts after this confirmation: 61 of 76 rows PASS, 15 GAP (RE_A 14 PASS; RE_B 15 PASS, 6 GAP; RE_C 20 PASS; RE_D 12 PASS, 9 GAP). The checklist status cells are not changed by this section; a row status moves only by the owner's step. The Operator question on the INV-27 residual stays open: does the Operator accept the INV-27 residual (no committed test node for the three absence paths) for the freeze, as OD-AF-42 ruling 9 did for INV-30, or must the probes be committed as gated tests?

## 8. Operator ruling OD-AF-47 (2026-12-22)

This section records a ruling given after the confirmation of section 7. It changes no verdict, count or row status. Ruling record: `docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md`.

| Open reason above | Ruling | Effect |
|---|---|---|
| FRZ-DEBT-04, 15 partial items (class O) | 1: out of the ARCH-FREEZE scope; return conditions stay | the class-O question is answered; the class-P reason is not decided by the ruling |
| FRZ-SEC-09 part A (class O) | 2: explicit limitation (automatic retention only in the Legal and Local Workspace hosts; memory cleanup wired nowhere), guarded by the STRICT-host retention test | the question is answered |
| FRZ-HRN-01, HRN-02, INV-27 residual (class O) | 7: accepted as residual risk on the M3 probes, as OD-AF-42 ruling 9 did for INV-30 | the question is answered on probes observed at 026479a8, to be repeated at the new M3 (human answer paths changed since, see the row application record); the probes are published in [`AFS_W7_10_INV27_PROBES_M3_evidence/`](AFS_W7_10_INV27_PROBES_M3_evidence/README.md) and are not tests in the suite; the class-P register corrections of HRN-01 (EX-D1-05, EX-D1-06, INV-15) are not decided by the ruling |

What the independent auditor still has to confirm per row: [`AFS_W7_10_OD_AF_47_ROW_APPLICATION.md`](AFS_W7_10_OD_AF_47_ROW_APPLICATION.md).

## 9. Correction of 2026-12-22: FRZ-SEC-01 and FRZ-TEN-04 reopened as GAP

Sections 1 to 7 are left as written (section 8 records OD-AF-47). This section corrects what follows from them.

**What contradicts the verdicts.** A probe at M3 `026479a835588a281517cf302e390e6770b725bc` showed that, through the `/runs` surface, an authenticated caller of one tenant can act on another tenant's runs: on a shipped host a run is executed and recorded under the other tenant, and reading and cancelling a run do not check which tenant owns it. The probe and its logs are local and untracked (`.tmp/proof/w7-10/runs_tenant/`). It was not run again for this correction.

**Where the PASS verdicts come from.** FRZ-SEC-01 and FRZ-TEN-04 are not among the 76 rows of this record. Their PASS verdicts at M3 are from the first row audit (local, untracked session records), which this record took as its starting point by re-auditing only the rows that audit left as GAP.

| Row | Verdict now | Reason |
|---|---|---|
| FRZ-SEC-01 | GAP | "tenant isolation proven" is contradicted by the probe |
| FRZ-TEN-04 | GAP | cross-tenant state access without explicit governed semantics is not blocked on that surface |

**Totals.** The counts for the 76 rows of this record are unchanged: 61 PASS, 15 GAP. With the two reopened rows the rows covered here are 78: 61 PASS, 17 GAP.

The repair is ordered by [OD-AF-48](../operator_decisions/OD-AF-48-W7-REPAIR-BEFORE-NEW-FREEZE-2026-12-22.md) (ruling 3); this correction does not state that it works. Update of the same day: the W7 package carries the repair of this surface (`22b82d37a6`, `858144cf4c`). Both rows are repaired, awaiting confirmation at the new M3; the verdicts above stay GAP until then. The status cells of the checklist and the acceptance matrix are not changed by this section; a row status moves only by the owner's step.
