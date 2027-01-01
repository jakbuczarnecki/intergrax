# ECS-S3-09: effect of the ARCH-FREEZE closure on the exact blockers

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-09).

Producer record, awaiting independent check. It accepts nothing and changes no disposition, verdict, audit file or
BLOCKS impact. No test or gate was run to write it. Rows A2-036, A7-017 and A7-020 belong to the Operator and are not
covered.

## Basis

All citations are read at `development` `5044a6c8357cd506480b07e4c32b59802b393c61`. ARCH-FREEZE is closed (published at
`1d6173e62b18d0bd141855d4ae7a4a98a6f75312`); M3 and FCS are `af686cd497310f2133eae49caac86428a2a77546`.
Paths below are relative to `docs/project/maintainers/qualification/`. "Register" is
`enterprise_debt_register/register.jsonl`; "delegated exception" is a row of
`enterprise_debt_register/OPERATOR_DELEGATED_RULINGS_2026-12-18_W2_03_FINAL.md`.

Verdicts: SETTLED means every required input is on record. PARTLY means some of it is. STILL BLOCKED means the closing
criterion of the row is not met by any record found.

## Rows

| Finding | Unblocking input required | What the closure records provide | Verdict | Citation |
|---|---|---|---|---|
| A4-011 | Owner document states what EBH-3/4 certified with exact SHAs (or TL-FIX-A closed by an executable classifier), names one layer-boundary owner, cross-links the other two layer documents | `docs/project/architecture/PLATFORM_FOUNDATION.md` has one authoritative statement of the layer rules with both cross-links (OD-AF-28 R4). It has no statement of what EBH-3/4 certified, names no layer-boundary owner and still says TL-FIX-A is not implemented. Register `EDER-F-0120` is a delegated exception, not a closure. OD-AF-35 O1 accepts split ownership for DOC-02/04 | PARTLY | Register `EDER-F-0120`; `arch_freeze_program/operator_decisions/OD-AF-28-W7-RULINGS-VARIANT-A-2026-12-19.md` R4 |
| A7-008 | Evidence at a named SHA and an owner for each of GAP-TEN-SEM-854, GAP-FRZ-IMPACT, GAP-LAYER-L9, GAP-LOCAL-UNTRACKED | Delegated exception only; its own text says it is not a closure and holds no evidence that the condition is met | STILL BLOCKED | Register `EDER-F-0187` at `3e1a49f3fe56c0a48ad836ee10ca61341123e85a` |
| A7-010 | A receiving owner and that owner's record of receipt for each deferred EBH-7 obligation | Delegated exception: no owner-acceptance record; task assignments are the receiving-owner record only by plan | STILL BLOCKED | Register `EDER-F-0189` at `3e1a49f3fe` |
| A7-014 | A per-row re-verdict of the 43 open PDC gap rows by a reader who did not write the PDC-X evidence | Delegated exception: per-row dispositions exist, no per-row re-verdict | STILL BLOCKED | Register `EDER-F-0193` at `3e1a49f3fe` |
| A7-015 | Recorded owner stage and reopen condition per exception-terminated deferral chain; F-D7-20 re-rated | Delegated exception: chains are named; owner stage and reopen condition per chain are not recorded | STILL BLOCKED | Register `EDER-F-0194` at `3e1a49f3fe` |
| A7-018 | Each of the seven queued HIST items reassigned in a record, or shown done with commit and evidence | Delegated exception: successor tasks exist (AFS-W6-08, AFS-W7-05); per-item reassignment is not recorded | STILL BLOCKED | Register `EDER-F-0197` at `3e1a49f3fe` |
| A7-023 | A recorded owner and a resolvable record id for each ownerless open entry; ARCH-FREEZE records the closing | Register `EDER-F-0202` is `CLOSED_VERIFIED`: 0 of 1073 rows lack a confirmed owner, with an independent review-run. The same count holds at the basis revision. The closure condition of that register row also asks for an independent audit of the assignments at M3 (PT-Q13); no statement of that audit was found. The disposition of this finding has no independent verdict | PARTLY | Register `EDER-F-0202` at `604b20de79cc64ce3e7434e71e1501d946d04ae0` |
| A7-034 | (a) the 25 confirmed HIGH ratings entered; (b) ARCH-FREEZE assessment of the 12 unrated rows, reason per row, and the assessed ratings entered | (a) all 25 are HIGH in the register. (b) the assessment with reasons is recorded, not applied: 10 of the 12 rows are still UNRATED in the register (1 HIGH, 1 LOW), and the reasons are not in `severity_rating_log.jsonl` | PARTLY | `arch_freeze_program/eder_triage/EDER_AGENT_FOLLOWUP_RECORD_AFS_W2_03_P30.md` section 7; register |
| A3-002 | Freeze SHA, then the acceptance matrix regenerated at it | The freeze SHA exists (M3). The matrix was not regenerated: its header keeps `AUDIT_BASELINE_SHA` `a0624e28ff77b061e83f3e10aab4c2a9083ee1b4` and says it is not regenerated from the checklist; only status cells moved | PARTLY | `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` header |
| A7-035 | Freeze SHA, then snapshot registers regenerated or retired at it (122 stale entries) | The freeze SHA exists. Snapshot labels were added; register `EDER-F-0214` is a delegated exception and says the 122 entries were not individually closed | PARTLY | Register `EDER-F-0214` at `3e1a49f3fe`; `AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md` lines 115-122 |
| A3-014 | Freeze SHA and an independent review of the re-pinned COMPAT-X and STATE-X closed-world counters and classifications at it | The freeze SHA exists. No independent review of the COMPAT-X or STATE-X counters at M3 was found; the counters recomputed at M3 in the AFS-W6-13 table are ROADMAP-REPLAY-X counters | PARTLY | `ARCH_FREEZE_SHA_LADDER.md` row M3; `arch_freeze_program/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md` |
| A3-030 | A broad ENT-AUDIT-X / EVOL-X FULL and FREEZE gate run at an exact closure SHA, then independent acceptance | FULL 91/91 at M3 (certifying run) and a FREEZE gate run 52692153793 at M3; the independent audit verdict is PASS_SCOPED. No run at the publication revision (DF-308); the ENT-AUDIT-X closure preflight fails (DF-307). Whether M3 is the "closure SHA" of this row is not stated by any record | PARTLY | `arch_freeze_program/w8_records/AFS_W8_02_CERTIFYING_RUN_RECORD.md`; `arch_freeze_program/w8_records/AFS_W8_03_INDEPENDENT_AUDIT.md` item 7; `arch_freeze_program/w7_records/AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md` |
| A6-001 | ENT-AUDIT-X owner confirmation that the A6-002 and A6-006 decisions (OD-REM-07) settle this row | No confirmation was found in the ARCH-FREEZE records; node `PT-E03` still names an A6-006 blocker | STILL BLOCKED | `arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md` row PT-E03 |

## Counts

- SETTLED: 0.
- PARTLY: 7 (A4-011, A7-023, A7-034, A3-002, A7-035, A3-014, A3-030).
- STILL BLOCKED: 6 (A7-008, A7-010, A7-014, A7-015, A7-018, A6-001).

No row is SETTLED, so the accounting files and their builder are unchanged.

## Open for the Operator

- Is a delegated exception acceptance of 2026-12-18 the D-2 accepted-limitation decision for the gaps behind A7-008,
  A7-010, A7-014, A7-015 and A7-018 (and register rows behind A4-011 and A7-035)? OPD-04 keeps that decision with the
  Operator, and no record read here applies it to these findings.
- Is M3 the "closure SHA" that A3-030 asks for?
