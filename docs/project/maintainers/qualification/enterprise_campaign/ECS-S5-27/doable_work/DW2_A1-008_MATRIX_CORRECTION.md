# DW2 A1-008 - exact acceptance-matrix correction (proposal, not applied)

Item ECS-S5-27-DW2, finding A1-008 (WB11, area record ECS-S5-25). Base revision `6e0837090cf3301c1fb28e72c70fd3f24b846022`. The matrix `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` is ARCH-FREEZE-owned and was NOT edited. Data: `DW2_A1-008_STAGE_TO_FRZ.jsonl` (107 stage-to-row pairs, 54 distinct FRZ rows).

## 1. What the records say
- Gap (AUD CONFIRMED_SCOPED, `ECS-S5-25/V_AUD_INDEPENDENT_VERIFICATION.md` line 50): in the matrix no FRZ row names any of the 8 stage ids as a whole token; the matrix uses family keys in SEMANTIC_OWNER (`EBH-2*`, `GOV-X*`). Missing: owner mapping of the 12 roadmap-linked rows to the 8 stages.
- Where the mapping exists: not in the matrix but in `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`, stage-contribution table, column "FRZ criteria informed" (4th data cell):

| Stage | Checklist line | FRZ rows named (ranges expanded) |
|---|---|---|
| EBH-2F | 364 | 36 rows (BND-01..06, OWN-01..05, CTR-01..06, TYP-01..06, PLG-01..08, REG-02, REG-09, RPL-02..04) |
| EBH-2F-R1 | 352 | 15 rows (BND-04, BND-05, OWN-03, CTR-01, CTR-02, CTR-06, TYP-01, TYP-03, PLG-02, RPL-02, RPL-03, EXE-01, EXE-03, REG-02, REG-09) |
| EBH-2F-R2 | 362 | 17 rows |
| EBH-2G-R2-R2 | 370 | 23 rows |
| GOV-X1-FINAL | 373 | 16 rows (GOV-01..10, EXE-01, EXE-02, EXE-07, TRC-06, TRC-07, TRC-10) |
| EBH-2E, EBH-2F-R1-R1, GOV-X1-GR10 | none | no stage-table row: the roadmap has lines for them (`PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` 419/2011, 435/2040, 2077) but no FRZ ids. EBH-2F-R1-R1 is a sub-stage of EBH-2F-R1 and GOV-X1-GR10 is stated to be subsumed under GOV-X1-FINAL (roadmap line 2077); a row mapping for these three is therefore not determined by any record. |

- All 54 FRZ ids resolve in the matrix (18 PASS, 89 pair-rows OPEN). The 8 roadmap-linked stages thus have a mapping for 5 stages and none for 3.
- Which "12 roadmap-linked rows" the finding means is not stated in the records. The union of FRZ-BND/CTR/EXE rows named by the five stages is 16 (BND-01..06, CTR-01..06, EXE-01, 02, 03, 07); the FRZ-BND-01..06 plus FRZ-CTR-01..06 set named under EBH-2F is exactly 12, which is the likely reading but is an inference, not a record.

## 2. Exact correction (old text, new text, evidence)
Rule, applied to column SEMANTIC_OWNER (4th cell) of each row in the jsonl: old text = the current cell; new text = the current cell followed by `; stages: <stage ids>` for the stages in the jsonl. No other column changes; no status, SHA or gap text changes. Evidence per row = the checklist line numbers in the jsonl (`checklist_line`) at the base revision. Rows for the 12 (BND/CTR) and the EXE rows:

| FRZ row | Matrix status | Old SEMANTIC_OWNER | New SEMANTIC_OWNER | Evidence (checklist lines) |
|---|---|---|---|---|
| FRZ-BND-01 | OPEN | `EBH-2*, EBH-3, EBH-4` | `EBH-2*, EBH-3, EBH-4; stages: EBH-2F` | L364 |
| FRZ-BND-02 | OPEN | `EBH-2*, EBH-3, EBH-4` | `EBH-2*, EBH-3, EBH-4; stages: EBH-2F` | L364 |
| FRZ-BND-03 | OPEN | `EBH-2*, EBH-3, EBH-4` | `EBH-2*, EBH-3, EBH-4; stages: EBH-2F` | L364 |
| FRZ-BND-04 | OPEN | `EBH-2*, EBH-3, EBH-4` | `EBH-2*, EBH-3, EBH-4; stages: EBH-2F, EBH-2F-R1, EBH-2G-R2-R2` | L364, L352, L370 |
| FRZ-BND-05 | OPEN | `EBH-2*, EBH-3, EBH-4` | `EBH-2*, EBH-3, EBH-4; stages: EBH-2F, EBH-2F-R1, EBH-2G-R2-R2` | L364, L352, L370 |
| FRZ-BND-06 | OPEN | `EBH-2*, EBH-3, EBH-4` | `EBH-2*, EBH-3, EBH-4; stages: EBH-2F` | L364 |
| FRZ-CTR-01 | OPEN | `EBH-2*, EBH-3, EBH-4` | `EBH-2*, EBH-3, EBH-4; stages: EBH-2F, EBH-2F-R1, EBH-2F-R2, EBH-2G-R2-R2` | L364, L352, L362, L370 |
| FRZ-CTR-02 | OPEN | `EBH-2*, EBH-3, EBH-4, **EBH-5**, **EBH-6**` | `EBH-2*, EBH-3, EBH-4, **EBH-5**, **EBH-6**; stages: EBH-2F, EBH-2F-R1, EBH-2G-R2-R2` | L364, L352, L370 |
| FRZ-CTR-03 | OPEN | `EBH-2*, EBH-3, EBH-4` | `EBH-2*, EBH-3, EBH-4; stages: EBH-2F, EBH-2F-R2` | L364, L362 |
| FRZ-CTR-04 | OPEN | `EBH-2*, EBH-3, EBH-4` | `EBH-2*, EBH-3, EBH-4; stages: EBH-2F, EBH-2F-R2, EBH-2G-R2-R2` | L364, L362, L370 |
| FRZ-CTR-05 | OPEN | `EBH-2*, EBH-3, EBH-4` | `EBH-2*, EBH-3, EBH-4; stages: EBH-2F, EBH-2F-R2, EBH-2G-R2-R2` | L364, L362, L370 |
| FRZ-CTR-06 | OPEN | `EBH-2*, EBH-3, EBH-4, **EBH-5**, **EBH-6**` | `EBH-2*, EBH-3, EBH-4, **EBH-5**, **EBH-6**; stages: EBH-2F, EBH-2F-R1, EBH-2F-R2, EBH-2G-R2-R2` | L364, L352, L362, L370 |
| FRZ-EXE-01 | PASS | `HARNESS-*, EBH-4, GOV-X*` | `HARNESS-*, EBH-4, GOV-X*; stages: EBH-2F-R1, GOV-X1-FINAL` | L352, L373 |
| FRZ-EXE-02 | PASS | `HARNESS-*, EBH-4, GOV-X*` | `HARNESS-*, EBH-4, GOV-X*; stages: GOV-X1-FINAL` | L373 |
| FRZ-EXE-03 | PASS | `HARNESS-*, EBH-4, GOV-X*` | `HARNESS-*, EBH-4, GOV-X*; stages: EBH-2F-R1` | L352 |
| FRZ-EXE-07 | PASS | `HARNESS-*, EBH-4, GOV-X*` | `HARNESS-*, EBH-4, GOV-X*; stages: GOV-X1-FINAL` | L373 |

Header note to add under the `EDER label` block (old: absent): `Stage keys in SEMANTIC_OWNER (`; stages: ...`) are taken from the stage-contribution table of PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md and name contribution only; a row status is unchanged by them.`

## 3. What remains
- The three stages without a row mapping (EBH-2E, EBH-2F-R1-R1, GOV-X1-GR10) and the identity of the "12 rows" need the ARCH-FREEZE acceptance-matrix owner; neither is decided here.
- The matrix is a point-in-time snapshot (its currency note says it is not regenerated from the checklist); applying the edit, and the independent check, are the owner's (ECS-S7-07 per the closure record). Nothing in this file edits a freeze record.
