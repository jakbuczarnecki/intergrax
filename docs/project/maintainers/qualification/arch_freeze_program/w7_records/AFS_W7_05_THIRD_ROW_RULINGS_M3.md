# AFS-W7-05 third independent row ruling at M3 (transcription)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

Transcribed by the AFS-W7-05-P437 recorder, who rules on nothing. The ruling is dated 2026-12-30, was made by a reviewer sub-session (item AFS-W7-05-P436) and is an advisory pre-review from reads only, not a Review PASS. The transcriber did not re-verify its statements. It changes no checklist status, writes no Operator decision and requests no ENTRY or CLOSED.

M3 = `af686cd497310f2133eae49caac86428a2a77546`. First ruling: [`AFS_W7_05_FINAL_ROW_RULINGS_M3.md`](AFS_W7_05_FINAL_ROW_RULINGS_M3.md). Second ruling: [`AFS_W7_05_SECOND_ROW_RULINGS_M3.md`](AFS_W7_05_SECOND_ROW_RULINGS_M3.md), with its [evidence](AFS_W7_05_SECOND_RULING_EVIDENCE_M3.md).

## Verdicts

| Row | Verdict | Basis as stated by the reviewer |
| --- | --- | --- |
| TYP-01 | CLOSED-WITH-DECLARED-RESIDUAL | OD-AF-107 with OD-AF-109 point 4. q2d2 8/8 in the final run digest; the ratchet test passed in `AFS_W7_05_SECOND_RULING_evidence/t3_typ_ratchet.xml`; the residual is the `pdc_x` part of the carry count (carry record line 168). |
| REG-05 | CLOSED-WITH-DECLARED-RESIDUAL | OD-AF-111 point 1 with OD-AF-107. T5 `tenant_x` 41 passed, 0 skipped; the file set matches `AFS_W7_05_M3_REAUDIT_evidence/REG05_COUNTER_REVIEW_M3.md:26`; the S5-27 rebuild check also ran inside the final run at M3 (77/77); DF-292 accepted as RESIDUAL, not PASS. |
| HRN-02 | REFUSED | The test part is settled (T2: 39 passed, 0 skipped, including the q29 baseline node). The row is "A-Z audit repeated current HEAD" and no scorecard section names `af686cd4`; the latest is at `277d417a70` (`AFS_W7_D1_HARNESS_FINAL_RECORDS.md:317`). `rows_m3_277d417a/WP_E_RERULING_T4_HRN02_CONFIRMATION.md:5` requires the scorecard repeated or carried at a new pin from a product fix. Settler: a scorecard section bound to `af686cd4`, carried or repeated, re-reading row R (section 7.7 at `:497` records the tenant defect the M3 product fix addressed), with independent confirmation; then declared residual under OD-AF-29 R21h and OD-AF-107. |
| HRN-05 | CLOSED-WITH-DECLARED-RESIDUAL | OD-AF-29 R21h: five Redis nodes, class ENV, provisional. |
| SEC-05 | REFUSED | Final run: 1 passed, 11 skipped; a skip is never a PASS. Identity with the T4 replay is not established (36 product files of the static closure differ). No existing decision carries it at M3 (OD-AF-85 point 5 is T4-bound; OD-AF-41 ruling 7 is consumed; OD-AF-28 R11 keeps it OPEN; OD-AF-107, 109 and 111 do not name it). Settlers: an independent equivalence record under specification section 1.8a rule 2, or the single file on Linux as root at `af686cd4` (needs Operator authorisation), or an Operator RESIDUAL decision. |
| AUD-07 | CLOSED | T4: 3 passed; the NEW/UNCHANGED part is carried by a probe on audit code with an empty diff. |
| DOC-01 | FAIL | OD-AF-85 point 3 covers four documents only. A fifth, `docs/project/architecture/satellites/PLATFORM_FOUNDATION_extended_depth.md` lines 106, 153, 154 and 157, lists `interaction_surface` as a current category for slack, teams and lab_json. Settler: repair all five documents, or an Operator extension. |
| REG-07 | CLOSED-WITH-DECLARED-RESIDUAL | OD-AF-111 point 2 with OD-AF-85 point 2 and OD-AF-107: all five reds of the final run have authority; ec04 is tolerated, not PASS. |

## Findings

| Severity | Finding |
| --- | --- |
| MEDIUM | A fifth document carries the DOC-01 defect (DF-293). |
| MEDIUM | No A-Z scorecard at `af686cd4`; the checklist cell cites `026479a8` (`docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md:291`) (DF-294). |
| MEDIUM | OD-AF-111 tolerates the ec04 red without a named ENV or OUT class, which invariant I-8 requires for every red at M3. Smallest fix: a record stating the class, inherited from OD-AF-85 point 2 or stated by the Operator (DF-295). |
| LOW | T1-T5 ran at `8302b12a8e` with a docs-only difference of HEAD; RAM unmeasured for some; the builder ran once in build mode. |
| LOW | The q29 node asserts only a non-zero inner return code. |
| LOW | The TYP-01 carry count includes `compat_x`, including the ec04 red, treated as outside the row by the second ruling's method. |

## Counters

| State | Rows |
| --- | --- |
| Closed | 179 |
| Declared residual | 31 |
| Refused | 3 (HRN-02, SEC-05, and FRZ-03, which is not ruled here) |
| FAIL | 1 (DOC-01) |
| Operator-answered | 6 |
| W8 | 5 |
| Total | 225 |

## Not verified by the reviewer

Git identity claims; sha256 digests; the raw JUnit of run 52758776104; the fifth document at M3 (it was read at `325a485923`); whether T3-T5 read documents that differ from M3; the causes of the baseline failures; the other areas of HRN-02; the completeness of the REG-07 eight-point delta; the Operator chat; several records that were not read.

## Later records of item P437 (not seen by the reviewer)

[DOC-01 repair](AFS_W7_05_DOC_01_REPAIR_M3.md), [A-Z scorecard section 8](AFS_W7_D1_HARNESS_FINAL_RECORDS.md), [SEC-05 equivalence facts](AFS_W7_05_SEC_05_EQUIVALENCE_FACTS_M3.md). None of them changes a verdict above.
