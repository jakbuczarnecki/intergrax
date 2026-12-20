# EDER settlement record at the M3^5 candidate (AFS-W7-10)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-10, FRZ-DEBT-04/05/06, N7)

Base: `origin/development` `112a1eb9f4ca1ddab5e39f05280770dfce8f073a`. Paths are relative to the repository root.

## Scope and rules applied

- Only rows whose closing evidence is in the repository at the base SHA are written (CLOSED, `closed_at_sha` = base SHA). The register guard `reviewed_by` differs from `closed_by`; rows with `needs_independent_audit: yes` carry an `independent_audit_ref`.
- Accepting (EXCEPTION_ACCEPTED), deferring and withdrawing a row is reserved to the Operator and is not written. Those rows stay open and are listed as proposals below.
- No criterion, specification, ticket or Operator decision record is changed.
- Edits: `EDER_REGISTER_EDITS_AFS_W7_10.jsonl` (register), `EDER_PARTIAL_INVENTORY_EDITS_AFS_W7_10.jsonl` (partial inventory); built by `build_eder_settlement_w7_10.py`, applied by `apply_eder_settlement_w7_10.py` (it reuses the `base_sha256` check of `apply_eder_agent_edits_p30.py`).

## Counters

| | before (112a1eb9) | after |
| --- | --- | --- |
| FIXED | 249 | 258 |
| ACCEPTED-RESIDUAL | 598 | 598 |
| N/A-EVIDENCED | 194 | 194 |
| UNDISPOSED | 32 | 23 |
| PARTIAL (inventory) | 33 | 24 (23 undisposed rows + EDER-D-0024, SUPERSEDED by the open EDER-D-0023) |
| `freeze_ready` | false | false |

## Rows closed (9)

| Row | Evidence (detail in the register row) |
| --- | --- |
| EDER-F-0025, EDER-F-0033 | W6-13 table row 2 and `w6_audits/AFS_W6_03_INDEPENDENT_VERDICT.md` (TOOL-LIFE-X CLOSED, independent auditor) |
| EDER-F-0047 | W6-13 table row 10 (PDC-X CLOSED scoped, `PDC_INDEPENDENT_AUDIT.md` PASS_SCOPED) |
| EDER-F-0050 | `w6_audits/AFS_W6_05_INDEPENDENT_VERDICT.md` (TRACE-X PASS 743, independent re-run); the W6-13 table does not list TRACE-X, so this closure rests on the W6-05 verdict (precedent EDER-D-0742) |
| EDER-F-0064 | W6-13 table row 9 and `w6_audits/AFS_W6_06_INDEPENDENT_VERDICT.md` (MCP-SERVER-X delta PASS) |
| EDER-D-0226 | W6-13 table row 8 and `w6_audits/AFS_W6_08_INDEPENDENT_VERDICT.md` (ENT-AUDIT-X closed by Operator waiver; HIST-85 FAIL 25/34 stands) |
| EDER-D-0262 | W6-13 table "CLOSED 10/10" |
| EDER-D-0177, EDER-D-0436 | `w7_records/AFS_W7_04_PT_VBN_VERDICT_RECORD.md` (7/7 PASS at M3', independent re-audit) and OD-AF-26 |

## Rows left for the Operator (23): proposals

Common limit: the pins (G2, R, FCS, M3^5) are still moving (OD-AF-37..39 re-pins; the M3^5 pin, the section 1.8 checkpoint and the certifying run are not in the repository at the base SHA), and no AFS-W7-17 record exists. Recommendation per row (ruling type; reason; consequence):

| Row | Recommended ruling | Reason | Consequence |
| --- | --- | --- | --- |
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
| EDER-D-0364, D-0393 | accept as limitation | CREATE identity and trusted history-evidence inventory not implemented; Operator Q2 decided it scoped, no code before G2 (P26 record) | residual qualification record needed |
| EDER-D-0460 | accept as limitation (X-1 live-only) | PROD-Q-P1 (roadmap row 578) is live-only | stays under PROD-Q |
| EDER-D-0505 | accept as limitation, or run the replay | HARNESS-W4 replay at the closure SHA is an AFS-W7-17 item, not delivered | artefact must be preserved outside `.tmp` if the replay is chosen |

## Not claimed

`freeze_ready` is not reached. No PASS, ENTRY or CLOSED claim for any FRZ row or qualification status is made here.
