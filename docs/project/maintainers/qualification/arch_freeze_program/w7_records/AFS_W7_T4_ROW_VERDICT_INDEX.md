# AFS-W7: row verdict index at T4 (AFS-W7-05-P325)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

Update 2026-12-29 (AFS-W7-05-P412): the state of these rows at M3 `af686cd4` is in the
[M3 g9 row carry record](AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md). This index is unchanged history for T4.

This index collects what the independent row auditors' files say for T4 = `277d417a70050850833c078bab1818be92d36145`
(T3 = `ef79ae447d20f71099aea0a045c25c93f777cbe8`). **It changes no status.** It rules no row, resolves no disagreement and decides
nothing about ENTRY or CLOSED. The FCS and M3 pins at T4 were made by delegates under OD-AF-51 and are **not ratified by the
Operator**.

A row marked CARRIES takes its verdict from the T3 verdict file, on the basis of `rows_m3_277d417a/W7_CARRY_FORWARD_T3_T4.md`
(196 rows; that audit
gave 200, and a later triage changed four of them). A row marked RE-RULE takes it from the T4 addendum named (29 rows; for the five rows with no verdict, the
carry-forward audit that says so). Paths are relative to `arch_freeze_program/w7_records/`.

## Evidence run at T4

Run **52013211953** (workflow `arch-freeze-m3-evidence`, event `pull_request`, workflow branch head `70ea1ad6bd`; each job checks
out T4). The addenda record that the run as a whole concluded `failure` because job `reg07-delta` had two failed tests.

| Job artifact | Digest |
|---|---|
| ent-audit-full | `sha256:49d0cf647b22ba82fff12658cce848310c3a48e69da258c6918cd16f81c310bb` |
| g24-single-process | `sha256:f084f806e6b614522549143ae6372fd47e32d97e7bd476bba025fc7708a83805` |
| reg07-delta | `sha256:2f039a02013ae6f8042708a305f349b22fc17e0cabc689bd314aabc3afe89267` |
| physq-replay | `sha256:a630c96d9661411cd57f007266847f685bc942232802b19d25d9b107dd8a3527` |
| harness-01-authoring | `sha256:98775ff1fc7bebc79ffc774acf033b4b120c9d4c897b35e541a01a310bf88805` |

**G-24** (an item of AFS-W7-07, not one of the 225 rows): CLOSED (satisfied) at T4 per `rows_m3_277d417a/WP_H_RERULING_T4.md`. The
evidence run id for the record beside KR-15, which that auditor asked for, is **52013211953**, job `g24-single-process`
(465 passed, one process).

**Correction, 2026-12-26:** run 51969581397 tested SHA `d3fd1274c9`; `7c5f48951a` is its branch head
(`rows_m3_277d417a/W7_CARRY_FORWARD_T3_T4.md`, section 6 point 1).

## Counters

| Family | Rows | PASS | PASS (A) | PASS (scoped) | EXCLUDED | N/A WITH EVIDENCE | RESIDUAL | FAIL | NOT DETERMINABLE | NOT RECORDED |
|---|---|---|---|---|---|---|---|---|---|---|
| AUD | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| BND | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CFG | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CMP | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CTL | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CTR | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DEBT | 6 | 4 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 |
| DOC | 6 | 4 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 |
| EVOL | 10 | 9 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| EXE | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| FRZ | 13 | 7 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 5 |
| GOV | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| HRN | 8 | 7 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| OBS | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| OWN | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| PLG | 8 | 6 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 |
| PRD | 12 | 5 | 5 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| REC | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| REG | 10 | 7 | 1 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| REL | 11 | 5 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| RPL | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SEC | 10 | 7 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| STA | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| TEN | 12 | 8 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 0 |
| TRC | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| TYP | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total** | 225 | 188 | 15 | 3 | 4 | 1 | 1 | 5 | 3 | 5 |

## Notes on the sources (recorded, not resolved)

- FRZ-REG-07: `WP_K_RERULING_T4.md` gives NOT DETERMINABLE (E) with a condition for the delta run; the later
  `WP_K_RERULING_T4_REG07.md`, which applies that condition to run 52013211953, gives FAIL (LOW). The index takes the later one.
- FRZ-REG-05: the auditor states that PASS (scoped) depends on reading OD-AF-79 and OD-AF-45 as outside the row.
- FRZ-DOC-02: the auditor states that the row would fail on the FRZ-DOC-01 lines if it covered any factual contradiction
  between canonical documents.
- FRZ-DEBT-04: `rows_m3_277d417a/WP_I_RERULING_T4_EDER0569.md` supersedes the closure recommendation of
  `rows_m3_277d417a/WP_I_RERULING_T4.md` and the premise of `rows_m3_277d417a/WP_I_RERULING_T4_DEBT04.md`. `EDER-D-0569` is not
  recorded closed. `PDC-D6-R024` stays RESIDUAL by OD-AF-82 point 4.
- FRZ-HRN-02, FRZ-HRN-08: `rows_m3_277d417a/WP_E_RERULING_T4_AFTER_TRIAGE.md` supersedes
  `rows_m3_277d417a/WP_E_RERULING_T4_FINAL.md` and `rows_m3_277d417a/WP_E_RERULING_T4.md` for these two rows; the earlier files
  stay on record.
- FRZ-TEN-02, TEN-04, TEN-05, TEN-11: all four were PASS in the T3 verdict file and are changed by
  `rows_m3_277d417a/WP_G_TRIAGE_T4_TEN_SANDBOX.md`. Cause: the `rag.retrieve` tenant argument, confirmed by a probe on the
  retrieval service, not end to end. FRZ-TEN-12, FRZ-SEC-04 and FRZ-SEC-05 are unchanged; for TEN-12 the auditor knows of no
  adversarial test for this argument.
- FRZ-HRN-02: `rows_m3_277d417a/WP_E_RERULING_T4_HRN02_CONFIRMATION.md`, the auditor's confirmation of section 7.7 by reading, is later than
  the files named in the line on HRN-02 and HRN-08 above and gives the HRN-02 verdict.
- Not indexed: the eight KR entries of the WP-K verdict file (not checklist rows).

## Rows

| Row | Verdict at T4 | Basis | Source file |
|---|---|---|---|
| FRZ-REG-08 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-SEC-01 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-SEC-04 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-SEC-05 | PASS (architecture part); provider part NOT_CLAIMED | RE-RULE | `rows_m3_277d417a/WP_G_RERULING_T4.md` |
| FRZ-SEC-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-SEC-09 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-REL-03 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-REL-05 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-REL-08 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-REL-09 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-REL-10 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-REL-11 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-PRD-02 | EXCLUDED (X-1), stays OPEN | RE-RULE | `rows_m3_277d417a/WP_L_RERULING_T4.md` |
| FRZ-PRD-03 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md` |
| FRZ-PRD-04 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md` |
| FRZ-PRD-08 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md` |
| FRZ-PRD-11 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md` |
| FRZ-PRD-12 | PASS (A) | CARRIES | `rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md` |
| FRZ-BND-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-BND-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-BND-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-BND-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-BND-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-BND-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-OWN-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` |
| FRZ-OWN-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` |
| FRZ-OWN-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` |
| FRZ-OWN-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` |
| FRZ-OWN-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` |
| FRZ-CTR-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-CTR-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-CTR-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-CTR-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-CTR-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-CTR-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-TYP-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-TYP-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-TYP-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-TYP-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-TYP-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-TYP-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-PLG-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` |
| FRZ-PLG-02 | N/A WITH EVIDENCE (X-3) | RE-RULE | `rows_m3_277d417a/WP_J_RERULING_T4.md` |
| FRZ-PLG-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` |
| FRZ-PLG-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` |
| FRZ-PLG-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` |
| FRZ-PLG-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` |
| FRZ-PLG-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` |
| FRZ-PLG-08 | RESIDUAL (UPGRADE part only) | RE-RULE | `rows_m3_277d417a/WP_J_RERULING_T4.md` |
| FRZ-RPL-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_C_ROW_VERDICTS.md` |
| FRZ-RPL-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_C_ROW_VERDICTS.md` |
| FRZ-RPL-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_C_ROW_VERDICTS.md` |
| FRZ-RPL-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_C_ROW_VERDICTS.md` |
| FRZ-EXE-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-EXE-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-EXE-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-EXE-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-EXE-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-EXE-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-EXE-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-GOV-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-GOV-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-GOV-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-GOV-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-GOV-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-GOV-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-GOV-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-GOV-08 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-GOV-09 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-GOV-10 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-OBS-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-OBS-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-OBS-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-OBS-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-OBS-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-OBS-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-OBS-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-TRC-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-TRC-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-TRC-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-TRC-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-TRC-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-TRC-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-TRC-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-TRC-08 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-TRC-09 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-TRC-10 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-TRC-11 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-TRC-12 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-STA-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-STA-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-STA-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-STA-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-STA-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-STA-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-STA-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-STA-08 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D2_ROW_VERDICTS.md` |
| FRZ-REC-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-REC-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-REC-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-REC-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-REC-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-REC-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-REC-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-REC-08 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-REC-09 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-REC-10 | PASS | CARRIES | `rows_m3_ef79ae44/WP_D1_ROW_VERDICTS.md` |
| FRZ-CMP-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-CMP-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-CMP-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-CMP-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-CMP-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-CMP-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-CMP-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-CMP-08 | PASS | CARRIES | `rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md` |
| FRZ-CFG-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CFG-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CFG-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CFG-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CFG-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CFG-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CFG-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CFG-08 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-SEC-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-SEC-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-SEC-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-SEC-08 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-SEC-10 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-REL-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-REL-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-REL-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-REL-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-REL-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-CTL-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CTL-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CTL-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CTL-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CTL-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CTL-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CTL-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CTL-08 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CTL-09 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CTL-10 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CTL-11 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-CTL-12 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-PRD-01 | EXCLUDED (X-1), stays OPEN | RE-RULE | `rows_m3_277d417a/WP_L_RERULING_T4.md` |
| FRZ-PRD-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md` |
| FRZ-PRD-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md` |
| FRZ-PRD-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md` |
| FRZ-PRD-09 | PASS | CARRIES | `rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md` |
| FRZ-PRD-10 | PASS | CARRIES | `rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md` |
| FRZ-REG-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-REG-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-REG-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-REG-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-REG-05 | PASS (scoped) | RE-RULE | `rows_m3_277d417a/WP_K_RERULING_T4.md` |
| FRZ-REG-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-REG-07 | FAIL (LOW) | RE-RULE | `rows_m3_277d417a/WP_K_RERULING_T4_REG07.md` |
| FRZ-REG-09 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-REG-10 | PASS | CARRIES | `rows_m3_ef79ae44/WP_K_ROW_VERDICTS.md` |
| FRZ-EVOL-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-EVOL-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-EVOL-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-EVOL-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-EVOL-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-EVOL-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-EVOL-07 | PASS (scoped, LIM-05) | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-EVOL-08 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-EVOL-09 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-EVOL-10 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-HRN-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-HRN-02 | PASS (scope: the A-Z audit was repeated and reported truthfully, not that rows R and Z are free of defects) | RE-RULE | `rows_m3_277d417a/WP_E_RERULING_T4_HRN02_CONFIRMATION.md` |
| FRZ-HRN-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-HRN-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-HRN-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-HRN-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-HRN-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| FRZ-HRN-08 | FAIL (High; RAG tool tenant not bound to the run; supersedes NOT DETERMINABLE) | RE-RULE | `rows_m3_277d417a/WP_E_RERULING_T4_AFTER_TRIAGE.md` |
| FRZ-DOC-01 | FAIL (LOW) | RE-RULE | `rows_m3_277d417a/WP_J_RERULING_T4.md` |
| FRZ-DOC-02 | PASS (one remark) | RE-RULE | `rows_m3_277d417a/WP_J_RERULING_T4.md` |
| FRZ-DOC-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` |
| FRZ-DOC-04 | PASS | RE-RULE | `rows_m3_277d417a/WP_J_RERULING_T4.md` |
| FRZ-DOC-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md` |
| FRZ-DOC-06 | EXCLUDED (X-1) | RE-RULE | `rows_m3_277d417a/WP_J_RERULING_T4.md` |
| FRZ-DEBT-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-DEBT-02 | EXCLUDED (X-1) | RE-RULE | `rows_m3_277d417a/WP_I_RERULING_T4.md` |
| FRZ-DEBT-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-DEBT-04 | NOT DETERMINABLE (class E) | RE-RULE | `rows_m3_277d417a/WP_I_RERULING_T4_EDER0569.md` |
| FRZ-DEBT-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-DEBT-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` |
| FRZ-FRZ-01 | NOT RECORDED (no verdict; W8 set) | RE-RULE | `rows_m3_277d417a/W7_CARRY_FORWARD_T3_T4.md` |
| FRZ-FRZ-02 | NOT RECORDED (no verdict; W8 set) | RE-RULE | `rows_m3_277d417a/W7_CARRY_FORWARD_T3_T4.md` |
| FRZ-FRZ-03 | PASS (carried from T3) | RE-RULE | `rows_m3_277d417a/WP_F_RERULING_T4.md` |
| FRZ-FRZ-04 | PASS | RE-RULE | `rows_m3_277d417a/WP_F_RERULING_T4.md` |
| FRZ-FRZ-05 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-FRZ-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-FRZ-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-FRZ-08 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-FRZ-09 | NOT RECORDED (no verdict; W8 set) | RE-RULE | `rows_m3_277d417a/W7_CARRY_FORWARD_T3_T4.md` |
| FRZ-FRZ-10 | NOT RECORDED (no verdict; W8 set) | RE-RULE | `rows_m3_277d417a/W7_CARRY_FORWARD_T3_T4.md` |
| FRZ-FRZ-11 | PASS (scoped, as recorded) | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-FRZ-12 | PASS | RE-RULE | `rows_m3_277d417a/WP_F_RERULING_T4_AUD05_FRZ12.md` |
| FRZ-FRZ-13 | NOT RECORDED (no verdict; W8 set) | RE-RULE | `rows_m3_277d417a/W7_CARRY_FORWARD_T3_T4.md` |
| FRZ-AUD-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-AUD-02 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-AUD-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-AUD-04 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-AUD-05 | PASS | RE-RULE | `rows_m3_277d417a/WP_F_RERULING_T4_AUD05_FRZ12.md` |
| FRZ-AUD-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-AUD-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-AUD-08 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-AUD-09 | PASS | CARRIES | `rows_m3_ef79ae44/WP_F_ROW_VERDICTS.md` |
| FRZ-AUD-10 | PASS (LIVE) | RE-RULE | `rows_m3_277d417a/WP_F_RERULING_T4.md` |
| FRZ-TEN-01 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-TEN-02 | NOT DETERMINABLE | RE-RULE | `rows_m3_277d417a/WP_G_TRIAGE_T4_TEN_SANDBOX.md` |
| FRZ-TEN-03 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-TEN-04 | FAIL | RE-RULE | `rows_m3_277d417a/WP_G_TRIAGE_T4_TEN_SANDBOX.md` |
| FRZ-TEN-05 | NOT DETERMINABLE | RE-RULE | `rows_m3_277d417a/WP_G_TRIAGE_T4_TEN_SANDBOX.md` |
| FRZ-TEN-06 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-TEN-07 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-TEN-08 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-TEN-09 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-TEN-10 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
| FRZ-TEN-11 | FAIL | RE-RULE | `rows_m3_277d417a/WP_G_TRIAGE_T4_TEN_SANDBOX.md` |
| FRZ-TEN-12 | PASS | CARRIES | `rows_m3_ef79ae44/WP_G_ROW_VERDICTS.md` |
