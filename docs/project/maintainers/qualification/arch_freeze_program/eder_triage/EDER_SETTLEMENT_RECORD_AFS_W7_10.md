# EDER settlement record at the M3^5 candidate (AFS-W7-10)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-10, FRZ-DEBT-04/05/06, N7)

Base: `origin/development` `112a1eb9f4ca1ddab5e39f05280770dfce8f073a`. Paths are relative to the repository root.

## Scope and rules applied

- Only rows whose closing evidence is in the repository at the base SHA are written (CLOSED, `closed_at_sha` = base SHA). The register guard `reviewed_by` differs from `closed_by`; rows with `needs_independent_audit: yes` carry an `independent_audit_ref`.
- Accepting (EXCEPTION_ACCEPTED), deferring and withdrawing a row is reserved to the Operator and is not written. Those rows stay open and are listed as proposals below.
- No criterion, specification, ticket or Operator decision record is changed.
- Edits: `EDER_REGISTER_EDITS_AFS_W7_10.jsonl` (register), applied by the existing `apply_eder_agent_edits_p30.py --edits ...` (its `base_sha256` check refuses the whole run on any mismatch); `EDER_PARTIAL_INVENTORY_EDITS_AFS_W7_10.jsonl` (the matching `partial:false` lines of the partial inventory, one per closed row).
- `reviewed_by` names the concrete independent record that verified each closure (auditor or session as written in that record), not a generic claim; a row without such a record is not closed. `closed_by` names this settlement session and this record.
- `closed_at_sha` = the base SHA `112a1eb9`, the commit at which the cited evidence was read. Earlier passes used the SHA of the commit holding their bucket or rulings record (W2-03 final pass, P27/P30 Operator passes); this settlement has no record commit of its own before the pull request is merged, so the SHA at which the evidence exists is used instead. The Operator or the reviewer may re-bind it.

## Counters

| | before (112a1eb9) | after |
| --- | --- | --- |
| FIXED | 249 | 256 |
| ACCEPTED-RESIDUAL | 598 | 598 |
| N/A-EVIDENCED | 194 | 194 |
| UNDISPOSED | 32 | 25 |
| PARTIAL (inventory) | 33 | 26 (25 undisposed rows + EDER-D-0024, SUPERSEDED by the open EDER-D-0023) |
| `freeze_ready` | false | false |

## Rows closed (7)

| Row | Evidence (detail in the register row) |
| --- | --- |
| EDER-F-0025, EDER-F-0033 | W6-13 table row 2 and `w6_audits/AFS_W6_03_INDEPENDENT_VERDICT.md` (TOOL-LIFE-X CLOSED); reviewed_by: independent quality auditor, host session local_11da1461-1388-444e-977b-5f04f703d652 |
| EDER-F-0047 | W6-13 table row 10 (PDC-X CLOSED scoped, `PDC_INDEPENDENT_AUDIT.md` PASS_SCOPED); reviewed_by: IA-GLOBAL session PDC-P8-IA-GLOBAL-INDEPENDENT-AUDITOR-6573093f-9178-4c2c-93a3-64b0a5b6c657 |
| EDER-F-0064 | W6-13 table row 9 and `w6_audits/AFS_W6_06_INDEPENDENT_VERDICT.md` (MCP-SERVER-X delta PASS); reviewed_by: auditor local_11da1461-1388-444e-977b-5f04f703d652 |
| EDER-D-0226 | W6-13 table row 8 and `w6_audits/AFS_W6_08_INDEPENDENT_VERDICT.md` (ENT-AUDIT-X closed by Operator waiver; HIST-85 FAIL 25/34 stands); reviewed_by: auditor local_11da1461-1388-444e-977b-5f04f703d652 |
| EDER-D-0177, EDER-D-0436 | `w7_records/AFS_W7_04_PT_VBN_VERDICT_RECORD.md` (7/7 PASS at M3', independent re-audit) and OD-AF-26; reviewed_by: independent read-only igx-reviewer of `PT_VBN_INDEPENDENT_VERDICT.md` (2026-12-19) |

Difference between D-0177/D-0436 and D-0010/D-0218 (checked in each closure_condition): D-0177 closes when AFS-W7-04 records 7/7 PASS for VBN 2.1-2.7 plus the SQLite annex at M3, and D-0436 when AFS-W7-04 produces the closing evidence; neither names the final FREEZE or FCS SHA, so the M3' W7-04 record satisfies them. D-0010 names FREEZE_SHA and D-0218 names FREEZE_CERTIFICATION_SHA, so they stay open and are proposals below.

Moved out of the first delivery (review of #2258): EDER-F-0050 (its closure_condition names AFS-W6-13 at M3 and the W6-13 table does not list TRACE-X) and EDER-D-0262 (the W6-13 table has no single independent reviewer record for the "CLOSED 10/10" total). Both are proposals below.

## Rows left for the Operator (25): proposals

Common limit: the pins (G2, R, FCS, M3^5) are still moving (OD-AF-37..39 re-pins; the M3^5 pin, the section 1.8 checkpoint and the certifying run are not in the repository at the base SHA), and no AFS-W7-17 record exists. Recommendation per row (ruling type; reason; consequence):

| Row | Recommended ruling | Reason | Consequence |
| --- | --- | --- | --- |
| EDER-D-0262 | accept the W6-13 table total as the closing evidence, or name a reviewer | the table states "CLOSED 10/10" but is not a single-auditor record; each per-row verdict is cited on the rows it covers | closes once a concrete independent reviewer record is named |
| EDER-F-0050 | accept the W6-05 independent verdict as the closing evidence | `w6_audits/AFS_W6_05_INDEPENDENT_VERDICT.md` records TRACE-X PASS 743 by an independent re-run, but the row's closure_condition is bound to AFS-W6-13 at M3, whose table lacks TRACE-X | row can close on the W6-05 verdict once the Operator accepts it as the closing evidence (precedent EDER-D-0742) |
| EDER-F-0053 | accept as limitation | P0/P2/P3 B6 closures and the Path B amendment are not among the ten W6-13 predecessors; no independent exact-SHA audit exists; B6 replay log not in tree | stays operator-scoped; needs an acceptance record and a review trigger |
| EDER-F-0056 | accept as limitation | SKILL-X is CLOSED scoped (W6-13 row 1: catalog witness, no full GOV-X2 replay); the surface change after acceptance was not re-audited in W6 | scope note stays; reopen if SKILL-X claims go beyond EC9 |
| EDER-D-0261 | accept as limitation | EXACT_BLOCKER matrix unchanged; follow-on predecessor work needs new tickets (D-W6-07 STOP) | blockers stay listed in the PRE-ENT matrix |
| EDER-D-0264 | accept as limitation | G-SKILL limited (RM:410); F10, OD-HIST04-A/B/C, T-IGX-034-C/D/G are not covered by the W6-13 table | residuals recorded, not passed |
| EDER-D-0592 | accept as limitation | five predecessors ACCEPT_SCOPED; their EXACT_BLOCKERs are outside the W6-13 table | as EDER-D-0264 |
| EDER-D-0595 | accept as limitation | roadmap row 426 rules G-SKILL a scoped limitation; no independent exact-SHA closure of G-SKILL | SKILL-X stays scoped |
| EDER-F-0079 | accept as limitation | TENANT-X independent PASS (W6-06); CONFIG-X and COMPAT-X rest on W6-07 family suites; the W7-04 verdict does not name them | independence limit recorded for CONFIG-X, COMPAT-X |
| EDER-D-0010, EDER-D-0218 | rule that the W7-04 verdict at M3' stands for the final FCS, or re-verify | verdict is 7/7 PASS at M3' `4ca3faaa`; the condition names FREEZE_SHA / FREEZE_CERTIFICATION_SHA, which has moved since (OD-AF-31..39) | if ruled "stands": close both on the W7-04 record plus the classified product delta; else re-run the VBN replay at M3^5 |
| EDER-D-0570 | withdraw as obsolete | OD-EBH7-SCOPE-RESIDUAL is required only if normative RPL gaps remain; the B6 blocker register shows 0 open RPL concerns and W7-04 executed T-B7-VBN-INDEPENDENT-ACCEPT (7/7 PASS) | decision register row closed by the withdrawal record |
| EDER-D-0567, D-0568, D-0569, D-0571 | close at the M3^5 certifying run, or accept the M3' evidence | M3' B6 audit PASS WITH CONDITIONS, F10 matrix C1 30 PASS + 2 N/A and C4 11/11, L3 replay 50340215596 PASS at M3'; the conditions name the final freeze pin, which is not yet replayed | rows close by a follow-up register edit after the replay, or by an Operator record accepting M3' as the replayed pin |
| EDER-D-0023 | accept as limitation | no AFS-W7-17 evidence: B0-B5 pre-execution failures have no typed-diagnostic test | residual qualification record needed (limitation of DG-001); EDER-D-0024 follows |
| EDER-D-0339, D-0340, D-0341, D-0344 | accept as limitation (X-1 live-only) | OD-D03-A-02..10 not ratified; D03-A/B/C blocked; live-only (PROD-Q, OD-AF-27) | ratification stays with PROD-Q |
| EDER-D-0364, D-0393 | accept as limitation | CREATE identity and trusted history-evidence inventory not implemented; Operator Q2 decided it scoped, no code before G2 (P26 record) | residual qualification record needed  **Erratum (OD-AF-44, 2026-12-21): the reason is swapped between the two rows. Correct: D-0364 = trusted history-evidence inventory is not implemented; D-0393 = stable CREATE identity is implemented, an independent audit is missing; see [OD-AF-44](../operator_decisions/OD-AF-44-INV-17-SINGLE-ROUND-EXCEPTION-AND-OD-AF-40-ERRATUM-2026-12-21.md).** |
| EDER-D-0460 | accept as limitation (X-1 live-only) | PROD-Q-P1 (roadmap row 578) is live-only | stays under PROD-Q |
| EDER-D-0505 | accept as limitation, or run the replay | HARNESS-W4 replay at the closure SHA is an AFS-W7-17 item, not delivered | artefact must be preserved outside `.tmp` if the replay is chosen |

## Not claimed

`freeze_ready` is not reached. No PASS, ENTRY or CLOSED claim for any FRZ row or qualification status is made here.

## OD-AF-40: Operator option A applied (19 rows)

The Operator ruled "Zatwierdzam opcję A" on 2026-12-21 (record `operator_decisions/OD-AF-40-W7-EDER-ROW-RULINGS-OPTION-A-2026-12-21.md`). Applied with `apply_eder_agent_edits_p30.py` from `EDER_REGISTER_EDITS_AFS_W7_10_OD_AF_40.jsonl`; the partial inventory lines are in `EDER_PARTIAL_INVENTORY_EDITS_AFS_W7_10_OD_AF_40.jsonl` (partial false, basis names OD-AF-40). Each row cites the record as `<path>#ruled-rows@4c51ddc41d15747ed8fbdbb3c44f3f97f4f5850f`.

- EXCEPTION_ACCEPTED (16): EDER-F-0053, F-0056, F-0079, D-0023, D-0261, D-0264, D-0592, D-0595, D-0364, D-0393, D-0505, and (X-1 / PROD-Q live-only) D-0339, D-0340, D-0341, D-0344, D-0460.
- CLOSED (2): EDER-F-0050 (W6-05 independent verdict), EDER-D-0262 (W6-13 table). reviewed_by is the W6 independent auditor session, closed_by is this application.
- WITHDRAWN (1): EDER-D-0570.
- Left for the M3^5 certifying run (6, UNDISPOSED): EDER-D-0010, D-0218, D-0567, D-0568, D-0569, D-0571.

Counters (`eder_freeze_counters.py`), before and after:

| Counter | Before | After |
| --- | --- | --- |
| ACCEPTED-RESIDUAL | 598 | 614 |
| FIXED | 256 | 258 |
| N/A-EVIDENCED | 194 | 195 |
| UNDISPOSED | 25 | 6 |
| partial (inventory true) | 26 | 7 |

`freeze_ready` stays false. No PASS, ENTRY or CLOSED claim for any FRZ row or qualification status is made.
