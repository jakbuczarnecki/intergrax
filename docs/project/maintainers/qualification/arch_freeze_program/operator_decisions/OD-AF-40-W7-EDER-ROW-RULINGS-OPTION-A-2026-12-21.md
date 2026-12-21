# DECISION - OD-AF-40 (AFS-W7-10) Operator rulings on 19 EDER rows (option A: 16 + 2 + 1)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-40-W7-EDER-ROW-RULINGS-OPTION-A-2026-12-21 |
| **Stage** | ARCH-FREEZE AFS-W7-10 |
| **Basis** | The 23 proposals in PR #2258 (`eder_triage/EDER_SETTLEMENT_RECORD_AFS_W7_10.md`, section "Rows left for the Operator"). Precedent: [`OD-AF-38-W7-ROW-AUDIT-RULINGS-M3P5-2026-12-20.md`](./OD-AF-38-W7-ROW-AUDIT-RULINGS-M3P5-2026-12-20.md). |
| **Date** | 2026-12-21 |
| **Transcribed by** | AFS-W7-10 implementer, on the orchestrator's instruction |

## Status

Proposed; effective when the Operator merges this PR. Publication of this record is not evidence.

## Operator ruling

Verbatim, Operator chat of 2026-12-21, recorded by the orchestrator at 2026-12-21T05:20:42Z: "Zatwierdzam opcję A" (English: "I approve option A").

Option A, as put to the Operator, has four groups (the Operator's chat message counted them as "18 rows"; the rows named in groups 1 to 3 are 16 + 2 + 1 = 19, and all 19 named rows are ruled here):

1. Accept as a recorded limitation (EXCEPTION_ACCEPTED), 16 rows: EDER-F-0053, EDER-F-0056, EDER-F-0079, EDER-D-0023, EDER-D-0261, EDER-D-0264, EDER-D-0592, EDER-D-0595, EDER-D-0364, EDER-D-0393, EDER-D-0505; and, live-environment-only (X-1 / PROD-Q): EDER-D-0339, EDER-D-0340, EDER-D-0341, EDER-D-0344, EDER-D-0460.
2. Accept the existing evidence as closing (CLOSED): EDER-F-0050 (W6-05 independent verdict `arch_freeze_program/w6_audits/AFS_W6_05_INDEPENDENT_VERDICT.md`, TRACE-X PASS 743) and EDER-D-0262 (W6-13 table "CLOSED 10/10").
3. Withdraw as obsolete (WITHDRAWN): EDER-D-0570 (B6 blocker register 0 open RPL concerns; W7-04 executed T-B7-VBN-INDEPENDENT-ACCEPT 7/7 PASS).
4. Not part of this record: EDER-D-0010, EDER-D-0218, EDER-D-0567, EDER-D-0568, EDER-D-0569, EDER-D-0571 stay as they are; they close at the M3^5 certifying run in a later step.

## Ruled rows

Group 1, accepted as a recorded limitation (EXCEPTION_ACCEPTED), 16 rows (the 11 limitation rows and the 5 live-only X-1 / PROD-Q rows):

| Row | Reason | Consequence |
| --- | --- | --- |
| EDER-F-0053 | P0/P2/P3 B6 closures and the Path B amendment are not among the ten W6-13 predecessors; no independent exact-SHA audit exists; B6 replay log not in tree | stays operator-scoped; review trigger: an independent exact-SHA audit of those closures is produced |
| EDER-F-0056 | SKILL-X is CLOSED scoped (W6-13 row 1: catalog witness, no full GOV-X2 replay); the surface change after acceptance was not re-audited in W6 | scope note stays; reopen if SKILL-X claims go beyond EC9 |
| EDER-F-0079 | TENANT-X independent PASS (W6-06); CONFIG-X and COMPAT-X rest on W6-07 family suites; the W7-04 verdict does not name them | independence limit recorded for CONFIG-X and COMPAT-X; reopen if an independence claim for them is made |
| EDER-D-0023 | no AFS-W7-17 evidence: B0-B5 pre-execution failures have no typed-diagnostic test | limitation of DG-001 recorded; review trigger: AFS-W7-17 adds a typed-diagnostic test; EDER-D-0024 follows |
| EDER-D-0261 | EXACT_BLOCKER matrix unchanged; follow-on predecessor work needs new tickets (D-W6-07 STOP) | blockers stay listed in the PRE-ENT matrix |
| EDER-D-0264 | G-SKILL limited (RM:410); F10, OD-HIST04-A/B/C, T-IGX-034-C/D/G are not covered by the W6-13 table | residuals recorded, not passed |
| EDER-D-0592 | five predecessors ACCEPT_SCOPED; their EXACT_BLOCKERs are outside the W6-13 table | residuals recorded, not passed (as EDER-D-0264) |
| EDER-D-0595 | roadmap row 426 rules G-SKILL a scoped limitation; no independent exact-SHA closure of G-SKILL | SKILL-X stays scoped |
| EDER-D-0364 | CREATE identity is not implemented; Operator Q2 decided it scoped, no code before G2 (P26 record) | limitation recorded; reopen if CREATE identity is claimed  **Erratum (OD-AF-44, 2026-12-21): the reason and reopen trigger of this row were swapped with the other row; see [OD-AF-44](./OD-AF-44-INV-17-SINGLE-ROUND-EXCEPTION-AND-OD-AF-40-ERRATUM-2026-12-21.md). Corrected: trusted history-evidence inventory is not implemented; reopen if a trusted history-evidence claim is made.** |
| EDER-D-0393 | trusted history-evidence inventory is not implemented; Operator Q2 decided it scoped, no code before G2 (P26 record) | limitation recorded; reopen if a trusted history-evidence claim is made  **Erratum (OD-AF-44, 2026-12-21): the reason and reopen trigger of this row were swapped with the other row; see [OD-AF-44](./OD-AF-44-INV-17-SINGLE-ROUND-EXCEPTION-AND-OD-AF-40-ERRATUM-2026-12-21.md). Corrected: stable CREATE identity is implemented (recorded run 23 passed at 1bf97ce8), an independent audit is missing; reopen if the stable CREATE identity is claimed as independently audited.** |
| EDER-D-0505 | HARNESS-W4 replay at the closure SHA is an AFS-W7-17 item, not delivered | limitation recorded; if the replay is later run, the artefact must be preserved outside .tmp |
| EDER-D-0339 | OD-D03-A-02..10 not ratified; D03-A/B/C blocked; live-only (PROD-Q, OD-AF-27) | ratification stays with PROD-Q |
| EDER-D-0340 | OD-D03-A-02..10 not ratified; D03-A/B/C blocked; live-only (PROD-Q, OD-AF-27) | ratification stays with PROD-Q |
| EDER-D-0341 | OD-D03-A-02..10 not ratified; D03-A/B/C blocked; live-only (PROD-Q, OD-AF-27) | ratification stays with PROD-Q |
| EDER-D-0344 | OD-D03-A-02..10 not ratified; D03-A/B/C blocked; live-only (PROD-Q, OD-AF-27) | ratification stays with PROD-Q |
| EDER-D-0460 | PROD-Q-P1 (roadmap row 578) is live-only | stays under PROD-Q |

Group 2, existing evidence accepted as closing (CLOSED):

| Row | Reason | Consequence |
| --- | --- | --- |
| EDER-F-0050 | W6-05 independent verdict AFS_W6_05_INDEPENDENT_VERDICT.md records TRACE-X PASS 743 by an independent re-run (auditor session local_11da1461-1388-444e-977b-5f04f703d652) | closes on that verdict as the closing evidence (precedent EDER-D-0742) |
| EDER-D-0262 | W6-13 predecessor closure table total CLOSED 10/10 (AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md); per-row independent verdicts are cited on the rows they cover | closes on that table as the closing evidence |

Group 3, withdrawn as obsolete (WITHDRAWN):

| Row | Reason | Consequence |
| --- | --- | --- |
| EDER-D-0570 | OD-EBH7-SCOPE-RESIDUAL is required only if normative RPL gaps remain; the B6 blocker register shows 0 open RPL concerns and W7-04 executed T-B7-VBN-INDEPENDENT-ACCEPT (7/7 PASS) | obsolete; the decision register row is closed by the withdrawal record |

## Rows left for the M3^5 certifying run (6)

EDER-D-0010, EDER-D-0218, EDER-D-0567, EDER-D-0568, EDER-D-0569, EDER-D-0571. They stay as they are; the freeze counter UNDISPOSED is 6 after this record is applied.

## Not decided here

No PASS claim, no qualification status, no change of the SHA ladder, no ENTRY, no CLOSED claim for any FRZ row, and no `freeze_ready` claim. Acceptance criteria are unchanged. An accepted limitation is a recorded limitation, not a pass.

## Answer time note (2026-12-21)

The Operator's answer "Zatwierdzam opcję A" was given in chat at 2026-12-21T05:16:32Z (read from the session transcript, 2026-12-21); 05:20:42Z is the time the orchestrator recorded it. This note adds the time only and changes no ruling.
