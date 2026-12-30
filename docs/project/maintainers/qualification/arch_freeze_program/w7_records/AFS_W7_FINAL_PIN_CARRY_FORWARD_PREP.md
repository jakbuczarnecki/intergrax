# W7 row verdicts: carry-forward from T4 to the final pin (preparation)

**Prepared before the final pin; claims no outcome.**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05, section 1.8a rules 2 and 4). Item: AFS-W7-05-P352.

Updated by AFS-W7-05-P372: PR 2361 (merge commit `7f6de042208e7b643574bd4dbd73933fe78269f2`) and PR 2360 (`9e3589c300510c263b2e6a5ae684e6ba97e3b2a1`) are merged; G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` is pinned ([`OD-AF-99`](../operator_decisions/OD-AF-99-G2-PIN-4d605cc0-2026-12-27.md)); `<R>`, `<FCS>`, `<M3>` are open. Section 2 replaces the earlier pre-classified table with one derived from the old-G2 to new-G2 diff. Re-ruling preparation: [`AFS_W7_FINAL_PIN_RERULING_PREP.md`](AFS_W7_FINAL_PIN_RERULING_PREP.md).

- **Form:** follows [`W7_CARRY_FORWARD_T3_T4.md`](rows_m3_277d417a/W7_CARRY_FORWARD_T3_T4.md). It is not an audit and rules no row.
- **T4:** `277d417a70050850833c078bab1818be92d36145` (verdicts in [`AFS_W7_T4_ROW_VERDICT_INDEX.md`](AFS_W7_T4_ROW_VERDICT_INDEX.md)).
- **Final pins:** `<G2>` pinned as above; `<R>`, `<FCS>`, `<M3>` open.
- **Scope:** changes no row status; decides nothing about ENTRY, admission or CLOSED.

## 1. Procedure

1. `git diff --name-only 277d417a70 <M3>`.
2. Map the paths through [`family_path_rules.tsv`](AFS_W7_M3_9D91C812_REQUALIFICATION_SCOPE_evidence/family_path_rules.tsv). Its rows that start with `OD-AF-50 heading:` are not path rules.
3. A path outside every rule is not thereby unaffected; read it against the row evidence.
4. The auditor decides CARRIES or RE-RULE per row. A row carries only with identical relevant inputs or an independent equivalence record.

## 2. Derived table: old G2 to new G2

Counts (225 rows): **203 touched, needs re-ruling**; **4 untouched by the diff, carried-forward candidate**; **18 not determined** (no evidence path could be resolved from the row verdict text and no family rule matches). Basis of the touched rows: A 19, B 19, C 67, D 98.

Derivation: `git diff --name-only 75879377930b 4d605cc0ce7ed1a469ee4b9a42441a91e411d999` (256 paths, 159 of them under `docs/`). Evidence paths per row were extracted by script from the row text of the `rows_m3_ef79ae44` and `rows_m3_277d417a` verdict files; Python imports were read statically at `9e3589c300`. It is a mechanical screen, not an audit: it rules no row, it can miss dynamic or prose-only dependencies, and every candidate needs the auditor's confirmation. No carried verdict is verified: each stays IMPLEMENTED — PENDING VERIFICATION until the one final certification (OD-AF-98).

| Basis | Meaning | Strength |
| --- | --- | --- |
| A | a cited evidence file of the row is in the diff | strong |
| B | a cited Python evidence file directly imports a changed product module | strong |
| C | a changed product module is only in the transitive import closure of the cited evidence | weak; an equivalence record may show the input is identical |
| D | no evidence hit; a diff path matches a `family_path_rules.tsv` rule of the row family | weak; same |

`T4` (`277d417a70`) differs from the old G2 outside `docs/` by 17 test and test-support paths, which this screen does not map; apply section 1 to the full diff at `<M3>`.

### 2.1 Summary by family

| Family | Rows | Touched | Carried candidate | Not determined |
| --- | --- | --- | --- | --- |
| AUD | 10 | 10 | 0 | 0 |
| BND | 6 | 6 | 0 | 0 |
| CFG | 8 | 8 | 0 | 0 |
| CMP | 8 | 0 | 2 | 6 |
| CTL | 12 | 10 | 2 | 0 |
| CTR | 6 | 6 | 0 | 0 |
| DEBT | 6 | 4 | 0 | 2 |
| DOC | 6 | 6 | 0 | 0 |
| EVOL | 10 | 10 | 0 | 0 |
| EXE | 7 | 7 | 0 | 0 |
| FRZ | 13 | 13 | 0 | 0 |
| GOV | 10 | 10 | 0 | 0 |
| HRN | 8 | 8 | 0 | 0 |
| OBS | 7 | 0 | 0 | 7 |
| OWN | 5 | 5 | 0 | 0 |
| PLG | 8 | 8 | 0 | 0 |
| PRD | 12 | 12 | 0 | 0 |
| REC | 10 | 10 | 0 | 0 |
| REG | 10 | 10 | 0 | 0 |
| REL | 11 | 11 | 0 | 0 |
| RPL | 4 | 1 | 0 | 3 |
| SEC | 10 | 10 | 0 | 0 |
| STA | 8 | 8 | 0 | 0 |
| TEN | 12 | 12 | 0 | 0 |
| TRC | 12 | 12 | 0 | 0 |
| TYP | 6 | 6 | 0 | 0 |

### 2.2 Rows

Paths are given as a set id (section 2.3). State: `re-rule` = touched by the diff; `carry` = untouched, carried-forward candidate; `n.d.` = not determined.

| Row | T4 verdict | State | Basis | Path set |
| --- | --- | --- | --- | --- |
| FRZ-AUD-01 | PASS | re-rule | D | S39 |
| FRZ-AUD-02 | PASS | re-rule | D | S39 |
| FRZ-AUD-03 | PASS | re-rule | D | S39 |
| FRZ-AUD-04 | PASS | re-rule | D | S39 |
| FRZ-AUD-05 | PASS | re-rule | D | S39 |
| FRZ-AUD-06 | PASS | re-rule | D | S39 |
| FRZ-AUD-07 | PASS | re-rule | D | S39 |
| FRZ-AUD-08 | PASS | re-rule | D | S39 |
| FRZ-AUD-09 | PASS | re-rule | D | S39 |
| FRZ-AUD-10 | PASS (LIVE) | re-rule | D | S39 |
| FRZ-BND-01 | PASS | re-rule | D | S8 |
| FRZ-BND-02 | PASS | re-rule | D | S8 |
| FRZ-BND-03 | PASS | re-rule | D | S8 |
| FRZ-BND-04 | PASS | re-rule | D | S8 |
| FRZ-BND-05 | PASS | re-rule | D | S8 |
| FRZ-BND-06 | PASS | re-rule | D | S8 |
| FRZ-CFG-01 | PASS | re-rule | C | S6 |
| FRZ-CFG-02 | PASS | re-rule | C | S6 |
| FRZ-CFG-03 | PASS | re-rule | C | S3 |
| FRZ-CFG-04 | PASS | re-rule | C | S6 |
| FRZ-CFG-05 | PASS | re-rule | C | S6 |
| FRZ-CFG-06 | PASS | re-rule | D | S23 |
| FRZ-CFG-07 | PASS | re-rule | D | S23 |
| FRZ-CFG-08 | PASS | re-rule | C | S6 |
| FRZ-CMP-01 | PASS | n.d. | - | - |
| FRZ-CMP-02 | PASS | n.d. | - | - |
| FRZ-CMP-03 | PASS | carry | - | - |
| FRZ-CMP-04 | PASS | n.d. | - | - |
| FRZ-CMP-05 | PASS | n.d. | - | - |
| FRZ-CMP-06 | PASS | n.d. | - | - |
| FRZ-CMP-07 | PASS | n.d. | - | - |
| FRZ-CMP-08 | PASS | carry | - | - |
| FRZ-CTL-01 | PASS | re-rule | C | S6 |
| FRZ-CTL-02 | PASS | re-rule | A | S27 |
| FRZ-CTL-03 | PASS | carry | - | - |
| FRZ-CTL-04 | PASS | re-rule | C | S3 |
| FRZ-CTL-05 | PASS | re-rule | C | S6 |
| FRZ-CTL-06 | PASS | re-rule | B | S3 |
| FRZ-CTL-07 | PASS | carry | - | - |
| FRZ-CTL-08 | PASS | re-rule | B | S3 |
| FRZ-CTL-09 | PASS | re-rule | C | S3 |
| FRZ-CTL-10 | PASS | re-rule | C | S6 |
| FRZ-CTL-11 | PASS | re-rule | C | S3 |
| FRZ-CTL-12 | PASS | re-rule | C | S6 |
| FRZ-CTR-01 | PASS | re-rule | D | S10 |
| FRZ-CTR-02 | PASS | re-rule | D | S10 |
| FRZ-CTR-03 | PASS | re-rule | D | S10 |
| FRZ-CTR-04 | PASS | re-rule | A | S11 |
| FRZ-CTR-05 | PASS | re-rule | D | S10 |
| FRZ-CTR-06 | PASS | re-rule | D | S10 |
| FRZ-DEBT-01 | PASS | n.d. | - | - |
| FRZ-DEBT-02 | EXCLUDED (X-1) | re-rule | A | S28 |
| FRZ-DEBT-03 | PASS | re-rule | C | S6 |
| FRZ-DEBT-04 | NOT DETERMINABLE (class E) | re-rule | A | S36 |
| FRZ-DEBT-05 | PASS | re-rule | A | S37 |
| FRZ-DEBT-06 | PASS | n.d. | - | - |
| FRZ-DOC-01 | FAIL (LOW) | re-rule | C | S6 |
| FRZ-DOC-02 | PASS (one remark) | re-rule | A | S34 |
| FRZ-DOC-03 | PASS | re-rule | D | S35 |
| FRZ-DOC-04 | PASS | re-rule | D | S35 |
| FRZ-DOC-05 | PASS | re-rule | D | S35 |
| FRZ-DOC-06 | EXCLUDED (X-1) | re-rule | D | S35 |
| FRZ-EVOL-01 | PASS | re-rule | D | S31 |
| FRZ-EVOL-02 | PASS | re-rule | D | S31 |
| FRZ-EVOL-03 | PASS | re-rule | D | S31 |
| FRZ-EVOL-04 | PASS | re-rule | D | S31 |
| FRZ-EVOL-05 | PASS | re-rule | D | S31 |
| FRZ-EVOL-06 | PASS | re-rule | D | S31 |
| FRZ-EVOL-07 | PASS (scoped, LIM-05) | re-rule | D | S31 |
| FRZ-EVOL-08 | PASS | re-rule | D | S31 |
| FRZ-EVOL-09 | PASS | re-rule | D | S31 |
| FRZ-EVOL-10 | PASS | re-rule | D | S31 |
| FRZ-EXE-01 | PASS | re-rule | D | S17 |
| FRZ-EXE-02 | PASS | re-rule | C | S6 |
| FRZ-EXE-03 | PASS | re-rule | D | S17 |
| FRZ-EXE-04 | PASS | re-rule | D | S17 |
| FRZ-EXE-05 | PASS | re-rule | C | S6 |
| FRZ-EXE-06 | PASS | re-rule | C | S3 |
| FRZ-EXE-07 | PASS | re-rule | C | S3 |
| FRZ-FRZ-01 | NOT RECORDED (no verdict; W8 set) | re-rule | D | S38 |
| FRZ-FRZ-02 | NOT RECORDED (no verdict; W8 set) | re-rule | D | S38 |
| FRZ-FRZ-03 | PASS (carried from T3) | re-rule | D | S38 |
| FRZ-FRZ-04 | PASS | re-rule | D | S38 |
| FRZ-FRZ-05 | PASS | re-rule | D | S38 |
| FRZ-FRZ-06 | PASS | re-rule | D | S38 |
| FRZ-FRZ-07 | PASS | re-rule | D | S38 |
| FRZ-FRZ-08 | PASS | re-rule | D | S38 |
| FRZ-FRZ-09 | NOT RECORDED (no verdict; W8 set) | re-rule | D | S38 |
| FRZ-FRZ-10 | NOT RECORDED (no verdict; W8 set) | re-rule | D | S38 |
| FRZ-FRZ-11 | PASS (scoped, as recorded) | re-rule | D | S38 |
| FRZ-FRZ-12 | PASS | re-rule | D | S38 |
| FRZ-FRZ-13 | NOT RECORDED (no verdict; W8 set) | re-rule | D | S38 |
| FRZ-GOV-01 | PASS | re-rule | D | S18 |
| FRZ-GOV-02 | PASS | re-rule | C | S6 |
| FRZ-GOV-03 | PASS | re-rule | C | S6 |
| FRZ-GOV-04 | PASS | re-rule | C | S3 |
| FRZ-GOV-05 | PASS | re-rule | C | S6 |
| FRZ-GOV-06 | PASS | re-rule | A | S19 |
| FRZ-GOV-07 | PASS | re-rule | A | S19 |
| FRZ-GOV-08 | PASS | re-rule | B | S3 |
| FRZ-GOV-09 | PASS | re-rule | D | S18 |
| FRZ-GOV-10 | PASS | re-rule | C | S3 |
| FRZ-HRN-01 | PASS | re-rule | D | S32 |
| FRZ-HRN-02 | PASS (scope: the A-Z audit was repeated and reported truthfully, not that rows R and Z are free of defects) | re-rule | A | S33 |
| FRZ-HRN-03 | PASS | re-rule | D | S32 |
| FRZ-HRN-04 | PASS | re-rule | D | S32 |
| FRZ-HRN-05 | PASS | re-rule | D | S32 |
| FRZ-HRN-06 | PASS | re-rule | C | S6 |
| FRZ-HRN-07 | PASS | re-rule | C | S6 |
| FRZ-HRN-08 | FAIL (High; RAG tool tenant not bound to the run; supersedes NOT DETERMINABLE) | re-rule | C | S6 |
| FRZ-OBS-01 | PASS | n.d. | - | - |
| FRZ-OBS-02 | PASS | n.d. | - | - |
| FRZ-OBS-03 | PASS | n.d. | - | - |
| FRZ-OBS-04 | PASS | n.d. | - | - |
| FRZ-OBS-05 | PASS | n.d. | - | - |
| FRZ-OBS-06 | PASS | n.d. | - | - |
| FRZ-OBS-07 | PASS | n.d. | - | - |
| FRZ-OWN-01 | PASS | re-rule | D | S9 |
| FRZ-OWN-02 | PASS | re-rule | D | S9 |
| FRZ-OWN-03 | PASS | re-rule | D | S9 |
| FRZ-OWN-04 | PASS | re-rule | C | S6 |
| FRZ-OWN-05 | PASS | re-rule | C | S6 |
| FRZ-PLG-01 | PASS | re-rule | C | S3 |
| FRZ-PLG-02 | N/A WITH EVIDENCE (X-3) | re-rule | A | S13 |
| FRZ-PLG-03 | PASS | re-rule | C | S6 |
| FRZ-PLG-04 | PASS | re-rule | C | S6 |
| FRZ-PLG-05 | PASS | re-rule | B | S3 |
| FRZ-PLG-06 | PASS | re-rule | D | S14 |
| FRZ-PLG-07 | PASS | re-rule | C | S6 |
| FRZ-PLG-08 | RESIDUAL (UPGRADE part only) | re-rule | A | S15 |
| FRZ-PRD-01 | EXCLUDED (X-1), stays OPEN | re-rule | A | S28 |
| FRZ-PRD-02 | EXCLUDED (X-1), stays OPEN | re-rule | D | S7 |
| FRZ-PRD-03 | PASS (A) | re-rule | A | S5 |
| FRZ-PRD-04 | PASS (A) | re-rule | D | S7 |
| FRZ-PRD-05 | PASS | re-rule | D | S7 |
| FRZ-PRD-06 | PASS | re-rule | D | S7 |
| FRZ-PRD-07 | PASS | re-rule | C | S3 |
| FRZ-PRD-08 | PASS (A) | re-rule | D | S7 |
| FRZ-PRD-09 | PASS | re-rule | C | S3 |
| FRZ-PRD-10 | PASS | re-rule | D | S7 |
| FRZ-PRD-11 | PASS (A) | re-rule | C | S6 |
| FRZ-PRD-12 | PASS (A) | re-rule | D | S7 |
| FRZ-REC-01 | PASS | re-rule | B | S3 |
| FRZ-REC-02 | PASS | re-rule | B | S3 |
| FRZ-REC-03 | PASS | re-rule | B | S6 |
| FRZ-REC-04 | PASS | re-rule | B | S3 |
| FRZ-REC-05 | PASS | re-rule | C | S6 |
| FRZ-REC-06 | PASS | re-rule | B | S3 |
| FRZ-REC-07 | PASS | re-rule | B | S3 |
| FRZ-REC-08 | PASS | re-rule | C | S3 |
| FRZ-REC-09 | PASS | re-rule | B | S3 |
| FRZ-REC-10 | PASS | re-rule | B | S3 |
| FRZ-REG-01 | PASS | re-rule | A | S29 |
| FRZ-REG-02 | PASS | re-rule | D | S1 |
| FRZ-REG-03 | PASS | re-rule | D | S1 |
| FRZ-REG-04 | PASS | re-rule | D | S1 |
| FRZ-REG-05 | PASS (scoped) | re-rule | A | S30 |
| FRZ-REG-06 | PASS | re-rule | D | S1 |
| FRZ-REG-07 | FAIL (LOW) | re-rule | D | S1 |
| FRZ-REG-08 | PASS (A) | re-rule | D | S1 |
| FRZ-REG-09 | PASS | re-rule | D | S1 |
| FRZ-REG-10 | PASS | re-rule | D | S1 |
| FRZ-REL-01 | PASS | re-rule | D | S4 |
| FRZ-REL-02 | PASS | re-rule | C | S6 |
| FRZ-REL-03 | PASS (A) | re-rule | D | S4 |
| FRZ-REL-04 | PASS | re-rule | C | S25 |
| FRZ-REL-05 | PASS (A) | re-rule | D | S4 |
| FRZ-REL-06 | PASS | re-rule | D | S4 |
| FRZ-REL-07 | PASS | re-rule | B | S26 |
| FRZ-REL-08 | PASS (A) | re-rule | A | S5 |
| FRZ-REL-09 | PASS (A) | re-rule | D | S4 |
| FRZ-REL-10 | PASS (A) | re-rule | C | S6 |
| FRZ-REL-11 | PASS (A) | re-rule | D | S4 |
| FRZ-RPL-01 | PASS | n.d. | - | - |
| FRZ-RPL-02 | PASS | n.d. | - | - |
| FRZ-RPL-03 | PASS | n.d. | - | - |
| FRZ-RPL-04 | PASS | re-rule | A | S16 |
| FRZ-SEC-01 | PASS (A) | re-rule | A | S2 |
| FRZ-SEC-02 | PASS | re-rule | C | S6 |
| FRZ-SEC-03 | PASS | re-rule | B | S3 |
| FRZ-SEC-04 | PASS (A) | re-rule | C | S3 |
| FRZ-SEC-05 | PASS (architecture part); provider part NOT_CLAIMED | re-rule | B | S3 |
| FRZ-SEC-06 | PASS | re-rule | B | S3 |
| FRZ-SEC-07 | PASS | re-rule | D | S24 |
| FRZ-SEC-08 | PASS | re-rule | C | S6 |
| FRZ-SEC-09 | PASS (A) | re-rule | C | S3 |
| FRZ-SEC-10 | PASS | re-rule | D | S24 |
| FRZ-STA-01 | PASS | re-rule | D | S22 |
| FRZ-STA-02 | PASS | re-rule | D | S22 |
| FRZ-STA-03 | PASS | re-rule | B | S3 |
| FRZ-STA-04 | PASS | re-rule | C | S3 |
| FRZ-STA-05 | PASS | re-rule | C | S3 |
| FRZ-STA-06 | PASS | re-rule | A | S19 |
| FRZ-STA-07 | PASS | re-rule | C | S3 |
| FRZ-STA-08 | PASS | re-rule | C | S3 |
| FRZ-TEN-01 | PASS | re-rule | C | S6 |
| FRZ-TEN-02 | NOT DETERMINABLE | re-rule | C | S6 |
| FRZ-TEN-03 | PASS | re-rule | C | S3 |
| FRZ-TEN-04 | FAIL | re-rule | C | S6 |
| FRZ-TEN-05 | NOT DETERMINABLE | re-rule | C | S6 |
| FRZ-TEN-06 | PASS | re-rule | B | S6 |
| FRZ-TEN-07 | PASS | re-rule | C | S6 |
| FRZ-TEN-08 | PASS | re-rule | C | S6 |
| FRZ-TEN-09 | PASS | re-rule | C | S6 |
| FRZ-TEN-10 | PASS | re-rule | C | S25 |
| FRZ-TEN-11 | FAIL | re-rule | C | S25 |
| FRZ-TEN-12 | PASS | re-rule | C | S6 |
| FRZ-TRC-01 | PASS | re-rule | D | S20 |
| FRZ-TRC-02 | PASS | re-rule | D | S20 |
| FRZ-TRC-03 | PASS | re-rule | C | S6 |
| FRZ-TRC-04 | PASS | re-rule | C | S6 |
| FRZ-TRC-05 | PASS | re-rule | C | S21 |
| FRZ-TRC-06 | PASS | re-rule | C | S6 |
| FRZ-TRC-07 | PASS | re-rule | C | S6 |
| FRZ-TRC-08 | PASS | re-rule | B | S3 |
| FRZ-TRC-09 | PASS | re-rule | D | S20 |
| FRZ-TRC-10 | PASS | re-rule | D | S20 |
| FRZ-TRC-11 | PASS | re-rule | C | S6 |
| FRZ-TRC-12 | PASS | re-rule | D | S20 |
| FRZ-TYP-01 | PASS | re-rule | C | S6 |
| FRZ-TYP-02 | PASS | re-rule | D | S12 |
| FRZ-TYP-03 | PASS | re-rule | D | S12 |
| FRZ-TYP-04 | PASS | re-rule | D | S12 |
| FRZ-TYP-05 | PASS | re-rule | D | S12 |
| FRZ-TYP-06 | PASS | re-rule | D | S12 |

### 2.3 Path sets

Numbers refer to section 2.4.

| Set | Paths |
| --- | --- |
| S1 | 53 |
| S2 | 10,47-49,53-69,71-85 |
| S3 | 47-49,53-69,71-85 |
| S4 | 54-55,108 |
| S5 | 47-49,52-69,71-85,103 |
| S6 | 53-69,71-85 |
| S7 | 1-16,47-52,86-90,102-105 |
| S8 | 1-16,109-111 |
| S9 | 1-16 |
| S10 | 91-92,106 |
| S11 | 18 |
| S12 | 106 |
| S13 | 46 |
| S14 | 53,61-85,121-126 |
| S15 | 18-32,35-42,53-69,71-85 |
| S16 | 47-85 |
| S17 | 56-89,93-94,109-111,116,118-119,121-126 |
| S18 | 116 |
| S19 | 47-49,53-69,71-85,102 |
| S20 | 56-57,101,118 |
| S21 | 85 |
| S22 | 54-55,58-60,108,117,119 |
| S23 | 47-52,90,102-105 |
| S24 | 61-85,121-126 |
| S25 | 47-49,51,53-69,71-85 |
| S26 | 47-49,52-69,71-85 |
| S27 | 47-49,52-69,71-85,108 |
| S28 | 35 |
| S29 | 47-49,51-69,71-87,102-126 |
| S30 | 53-69,71-85,91-92 |
| S31 | 91-92 |
| S32 | 56-57,118 |
| S33 | 43-45,53-69,71-85 |
| S34 | 33-34 |
| S35 | 17 |
| S36 | 46-49,53-69,71-85 |
| S37 | 46-49,51-69,71-85,91-92,102-105,108 |
| S38 | 17,93-100,107,109-111 |
| S39 | 93-100,107,120 |

### 2.4 Touching paths

| # | Path |
| --- | --- |
| 1 | `applications/dispute_sim_application/host/factory.py` |
| 2 | `applications/dispute_sim_application/serving/fastapi_router.py` |
| 3 | `applications/dispute_sim_application/tests/host/conftest.py` |
| 4 | `applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py` |
| 5 | `applications/governed_contractor_application/host/factory.py` |
| 6 | `applications/governed_contractor_application/tests/host/test_strict_factory_post_run_governance.py` |
| 7 | `applications/lab_application/host/run_tenant_gate.py` |
| 8 | `applications/legal_application/host/factory.py` |
| 9 | `applications/legal_application/tests/host/test_legal_host_app.py` |
| 10 | `applications/legal_application/tests/host/test_legal_runs_tenant_binding.py` |
| 11 | `applications/local_workspace_application/host/factory.py` |
| 12 | `applications/local_workspace_application/serving/tenant_authority.py` |
| 13 | `applications/local_workspace_application/tests/host/test_lkw_host_tenant_gate.py` |
| 14 | `applications/research_application/host/factory.py` |
| 15 | `applications/research_application/serving/fastapi_router.py` |
| 16 | `applications/research_application/tests/host/test_research_host_tenant_gate.py` |
| 17 | `docs/** (159 changed paths, rule ^docs/)` |
| 18 | `docs/project/architecture/AGENT_CONTRACTS_AND_ASSEMBLY.md` |
| 19 | `docs/project/architecture/CONTEXT_ENGINEERING.md` |
| 20 | `docs/project/architecture/INTEGRATIONS.md` |
| 21 | `docs/project/architecture/LLM_ADAPTERS.md` |
| 22 | `docs/project/architecture/NEXUS_EXECUTION_FLOW.md` |
| 23 | `docs/project/architecture/ORCHESTRATION.md` |
| 24 | `docs/project/architecture/PLATFORM_PLUGINS.md` |
| 25 | `docs/project/architecture/satellites/AGENT_CONTRACTS_AND_ASSEMBLY_extended_depth.md` |
| 26 | `docs/project/architecture/satellites/INTEGRATIONS_provider_catalog.md` |
| 27 | `docs/project/architecture/satellites/MODALITY_tool_surface_detail.md` |
| 28 | `docs/project/architecture/satellites/NEXUS_EXECUTION_FLOW_extended_depth.md` |
| 29 | `docs/project/architecture/satellites/ORCHESTRATION_production_gates.md` |
| 30 | `docs/project/architecture/satellites/PLATFORM_FOUNDATION_extended_depth.md` |
| 31 | `docs/project/architecture/satellites/RELIABILITY_FAILURE_AND_HITL_production_gates.md` |
| 32 | `docs/project/architecture/satellites/UNIFIED_EXECUTION_RUNTIME_runtime_extended.md` |
| 33 | `docs/project/capabilities/architecture/SCENARIO_FACTORY.md` |
| 34 | `docs/project/capabilities/plan/SCENARIO_FACTORY.md` |
| 35 | `docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` |
| 36 | `docs/project/maintainers/qualification/arch_freeze_program/manifests/FINAL_INDEX.json` |
| 37 | `docs/project/maintainers/qualification/arch_freeze_program/manifests/FINAL_SUMMARY.md` |
| 38 | `docs/project/maintainers/qualification/arch_freeze_program/manifests/README.md` |
| 39 | `docs/project/maintainers/qualification/arch_freeze_program/manifests/composition_manifest.json` |
| 40 | `docs/project/maintainers/qualification/arch_freeze_program/manifests/contract_manifest.json` |
| 41 | `docs/project/maintainers/qualification/arch_freeze_program/manifests/layer_manifest.json` |
| 42 | `docs/project/maintainers/qualification/arch_freeze_program/manifests/ownership_manifest.json` |
| 43 | `docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_D1_HARNESS_FINAL_RECORDS.md` |
| 44 | `docs/project/maintainers/qualification/arch_freeze_program/w7_records/rows_m3_277d417a/WP_G_TRIAGE_T4_TEN_SANDBOX.md` |
| 45 | `docs/project/maintainers/qualification/arch_freeze_program/w7_records/rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` |
| 46 | `docs/project/maintainers/qualification/platform_domain_completeness/PDC_EXCEPTION_REGISTER.md` |
| 47 | `intergrax/applications/_shared/application_owned_tool_conformance.py` |
| 48 | `intergrax/applications/_shared/application_owned_tool_wiring.py` |
| 49 | `intergrax/applications/_shared/harness_host_runtime.py` |
| 50 | `intergrax/applications/_shared/host_tenant_refusal.py` |
| 51 | `intergrax/applications/_shared/mcp_server_engine.py` |
| 52 | `intergrax/applications/_shared/queue_worker_wiring.py` |
| 53 | `intergrax/integrations/_shared/cloud_task_queue.py` |
| 54 | `intergrax/queueing/providers/celery/celery_task_queue.py` |
| 55 | `intergrax/queueing/task_index.py` |
| 56 | `intergrax/runtime/nexus/errors/tool_scope_violation_error.py` |
| 57 | `intergrax/runtime/nexus/tools/invoker.py` |
| 58 | `intergrax/runtime/task/host_tenant_gate.py` |
| 59 | `intergrax/runtime/task/nexus_worker_execution.py` |
| 60 | `intergrax/runtime/task/worker_bootstrap.py` |
| 61 | `intergrax/tools/core/run_tenant_handler.py` |
| 62 | `intergrax/tools/providers/codecraft/service.py` |
| 63 | `intergrax/tools/providers/database/handlers.py` |
| 64 | `intergrax/tools/providers/document/handlers.py` |
| 65 | `intergrax/tools/providers/eval/handlers.py` |
| 66 | `intergrax/tools/providers/graph/handlers.py` |
| 67 | `intergrax/tools/providers/interaction/handlers.py` |
| 68 | `intergrax/tools/providers/message_bus/handlers.py` |
| 69 | `intergrax/tools/providers/notify/handlers.py` |
| 70 | `intergrax/tools/providers/rag/USAGE.md` |
| 71 | `intergrax/tools/providers/rag/graph_maintenance_handler.py` |
| 72 | `intergrax/tools/providers/rag/graph_maintenance_service.py` |
| 73 | `intergrax/tools/providers/rag/handler.py` |
| 74 | `intergrax/tools/providers/rag/index_lifecycle_handler.py` |
| 75 | `intergrax/tools/providers/rag/ingest_handler.py` |
| 76 | `intergrax/tools/providers/rag/ingest_job_handler.py` |
| 77 | `intergrax/tools/providers/rag/ingest_job_service.py` |
| 78 | `intergrax/tools/providers/rag/ingest_service.py` |
| 79 | `intergrax/tools/providers/rag/lifecycle_handler.py` |
| 80 | `intergrax/tools/providers/rag/list_collections_handler.py` |
| 81 | `intergrax/tools/providers/rag/preview_handler.py` |
| 82 | `intergrax/tools/providers/rag/run_tenant.py` |
| 83 | `intergrax/tools/providers/records/handlers.py` |
| 84 | `intergrax/tools/providers/vector_store/handlers.py` |
| 85 | `intergrax/tools/registry/runtime.py` |
| 86 | `testing_support/npsc5f_final_evidence_plane_drift.py` |
| 87 | `testing_support/npsc5f_r3_h1_upstream_event_drift.py` |
| 88 | `tests/fixtures/compat_x/accepted_shim_delta_replay_x_05549f9.json` |
| 89 | `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json` |
| 90 | `tests/integration/applications/test_unified_execution_entry_j3.py` |
| 91 | `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py` |
| 92 | `tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py` |
| 93 | `tests/qualification/ebh_7/_constants.py` |
| 94 | `tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py` |
| 95 | `tests/qualification/roadmap_replay_x/_afs_w7_05_final_pkg_prod_delta.py` |
| 96 | `tests/qualification/roadmap_replay_x/_afs_w7_05_p233_prod_delta.py` |
| 97 | `tests/qualification/roadmap_replay_x/_afs_w7_05_p353_prod_delta.py` |
| 98 | `tests/qualification/roadmap_replay_x/_prod_delta_disposition.py` |
| 99 | `tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py` |
| 100 | `tests/qualification/roadmap_replay_x/test_roadmap_replay_x_row_head_freshness.py` |
| 101 | `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py` |
| 102 | `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py` |
| 103 | `tests/unit/applications/test_fc2_queue_worker_fail_closed.py` |
| 104 | `tests/unit/applications/test_host_tenant_bound_execution.py` |
| 105 | `tests/unit/applications/test_queue_worker_active_work_wiring.py` |
| 106 | `tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py` |
| 107 | `tests/unit/governance/test_igx_goal_spec.py` |
| 108 | `tests/unit/queueing/providers/test_celery_task_queue.py` |
| 109 | `tests/unit/runtime/architecture/test_gr10_r12_r2_worker_continuation_durability_mode.py` |
| 110 | `tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py` |
| 111 | `tests/unit/runtime/architecture/test_npsc5f_r3_final_h1_upstream_runtime_event_drift_reconciliation.py` |
| 112 | `tests/unit/runtime/background_execution/test_background_execution_bootstrap.py` |
| 113 | `tests/unit/runtime/background_execution/test_ue_11e_redelivery_recovery.py` |
| 114 | `tests/unit/runtime/background_execution/test_ue_9a_background_identity_redelivery.py` |
| 115 | `tests/unit/runtime/capacity/test_capacity_events_gate.py` |
| 116 | `tests/unit/runtime/execution/deadline_authority/test_harness_02_r1a_qualification.py` |
| 117 | `tests/unit/runtime/long_running/test_pba_fix_a_checkpoint_port_consumption.py` |
| 118 | `tests/unit/runtime/nexus/test_ecs_x_prodv_r2_production_paths.py` |
| 119 | `tests/unit/runtime/task/test_nexus_worker_governance_admission.py` |
| 120 | `tests/unit/testing_support/test_npsc5f_final_protected_drift.py` |
| 121 | `tests/unit/tools/core/test_handler.py` |
| 122 | `tests/unit/tools/core/test_run_tenant_bound_tools.py` |
| 123 | `tests/unit/tools/core/test_tool_tenant_isolation_gates.py` |
| 124 | `tests/unit/tools/providers/message_bus/test_message_bus_extensions.py` |
| 125 | `tests/unit/tools/providers/rag/test_rag_retrieve.py` |
| 126 | `tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py` |

## 3. Re-bound regardless of rows

Each item below is bound to a SHA, so none is carried: it is produced or re-run at the new pin.

| Evidence item | Diff effect on its inputs | State |
| --- | --- | --- |
| Certifying run (full CI and certification) | product and test paths changed | to produce once (OD-AF-98) |
| ECAP 2.C | SHA-bound | re-bind |
| VBN | SHA-bound | re-bind |
| EBH-7 B6 and L3 replay | `tests/qualification/ebh_7/` paths in the diff | re-bind and replay |
| PT-Q02 | SHA-bound; `tests/qualification/prod_q/` path in the diff | re-bind |
| RB-2 / IIAC binding | bound to the G2 SHA | re-bind after OD-AF-12 |
| N2 checks | SHA-bound | re-bind |
| Manifest drift | `docs/` and source paths changed | re-run at the new pin |
| Pre-freeze ENT baseline | SHA-bound | re-bind |

## 4. Auditor brief per work package

Common to every package: independent of the implementers (section 1.8a rule 1); read-only; state the SHA of every cited run; classify each own row CARRIES or RE-RULE against `git diff --name-only 277d417a70 <M3>`; re-rule only rows that do not carry; change no status. Prior verdict files: `rows_m3_ef79ae44/WP_<X>_ROW_VERDICTS.md` and the T4 addenda in [`rows_m3_277d417a/`](rows_m3_277d417a/).

| Package | Families | Specific points |
|---|---|---|
| C | RPL | states per section 2.2. |
| D1 | EXE, GOV, REC | states per section 2.2. |
| D2 | TRC, STA | states per section 2.2. |
| E | CFG, CTL, HRN | HRN-08 is re-ruled after the DF-250 fix; OD-AF-85 point 7 covers only `EX-L-10`. |
| F | AUD, EVOL, FRZ | prod-delta ledger and `/contracts/` inputs; the W8 set stays with AFS-W8-03. |
| G | SEC, TEN | TEN-02, TEN-04, TEN-05, TEN-11 are not PASS at T4; check `rag.retrieve`, `rag.ingest_document` and the index lifecycle tools (DF-250 scope); OD-AF-85 points 5 and 8 ([row application](AFS_W7_05_OD_AF_85_ROW_APPLICATION.md)). |
| H | BND, CMP, CTR, TYP (and item G-24) | inputs: application hosts, `/contracts/`, `compat_x`. |
| I | DEBT, REL | DEBT-04 has no PASS at T4 (NOT DETERMINABLE; see DF-252 below). |
| J | DOC, OWN, PLG | OD-AF-85 points 3 and 4. |
| K | OBS, REG | OD-AF-85 points 2 and 6. |
| L | PRD | X-1 rows stay under their exclusion. |

## 5. Open inputs

- **Independence recognition for the new SHA:** OD-AF-82 point 14 recognises the AI auditor for `277d417a70` only; for `<M3>` it is not determined.
- **DF-252 replay:** an independent B6 auditor session dispatches the `ebh7_p3_l3` replay itself at the final pin and judges that run; `EDER-D-0569` stays open until then.

## 6. What this preparation did not do

- No diff against `<M3>` exists, so no classification here is final.
- No test or qualification run was executed, no row was ruled and no status changed.
