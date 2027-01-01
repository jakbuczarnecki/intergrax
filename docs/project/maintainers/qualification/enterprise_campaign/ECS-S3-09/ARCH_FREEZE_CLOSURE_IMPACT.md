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
| A4-011 | Owner document states what EBH-3/4 certified with exact SHAs (or TL-FIX-A closed by an executable classifier), names one layer-boundary owner, cross-links the other two layer documents | Met: `docs/project/architecture/PLATFORM_FOUNDATION.md` holds the one authoritative statement of the layer rules with both cross-links (OD-AF-28 R4), and it names the Platform Foundation domain as owner of the tier-boundary posture; the P96 DOC02 review rates this RESOLVED AT THE CANDIDATE `9d91c8120c83b6de36e1d7f164f78e351ee97002`, the W7-08 BND row record reads "A4-011 fixed", and OD-AF-35 O1 names A4-011 in its split-ownership ruling. Not met: the document does not state what EBH-3/4 certified with exact SHAs, and the TL-FIX-A plan block (`docs/project/maintainers/plans/PLATFORM_FOUNDATION.md`) still reads `PLANNED` although the owner document cites an executable gate (`scripts/maintenance/check_closed_world_tier_gate.py`). Both reviews are earlier than M3. Register `EDER-F-0120` is a delegated exception, not a closure | PARTLY | Register `EDER-F-0120`; `arch_freeze_program/operator_decisions/OD-AF-28-W7-RULINGS-VARIANT-A-2026-12-19.md` R4; `arch_freeze_program/w7_records/AFS_W7_05_P96_DOC02_AUTHORITY_REVIEW_RECORD.md`; `arch_freeze_program/w7_records/AFS_W7_08_BND_ROW_RECORD_M3PPPP.md` |
| A7-008 | Evidence at a named SHA and an owner for each of GAP-TEN-SEM-854, GAP-FRZ-IMPACT, GAP-LAYER-L9, GAP-LOCAL-UNTRACKED | Delegated exception only. The register row is linked to this finding (`EDER-F-0187`, `origin.id` EQOA-A7-008), but the acceptance is not item-specific, its own text says it is not a closure, and it holds no evidence that the condition is met | STILL BLOCKED | Register `EDER-F-0187` at `3e1a49f3fe56c0a48ad836ee10ca61341123e85a` |
| A7-010 | A receiving owner and that owner's record of receipt for each deferred EBH-7 obligation | Delegated exception: no owner-acceptance record; task assignments are the receiving-owner record only by plan | STILL BLOCKED | Register `EDER-F-0189` at `3e1a49f3fe` |
| A7-014 | A per-row re-verdict of the 43 open PDC gap rows by a reader who did not write the PDC-X evidence | Delegated exception: per-row dispositions exist, no per-row re-verdict | STILL BLOCKED | Register `EDER-F-0193` at `3e1a49f3fe` |
| A7-015 | Recorded owner stage and reopen condition per exception-terminated deferral chain; F-D7-20 re-rated | Delegated exception: chains are named; owner stage and reopen condition per chain are not recorded | STILL BLOCKED | Register `EDER-F-0194` at `3e1a49f3fe` |
| A7-018 | Each of the seven queued HIST items reassigned in a record, or shown done with commit and evidence | Delegated exception: successor tasks exist (AFS-W6-08, AFS-W7-05); per-item reassignment is not recorded | STILL BLOCKED | Register `EDER-F-0197` at `3e1a49f3fe` |
| A7-023 | A recorded owner and a resolvable record id for each ownerless open entry; ARCH-FREEZE records the closing | Register `EDER-F-0202` is `CLOSED_VERIFIED`: 0 of 1073 rows lack a confirmed owner, with an independent review-run. The same count holds at the basis revision. The closure condition of that register row also asks for an independent audit of the assignments at M3 (PT-Q13); no statement of that audit was found. The disposition of this finding has no independent verdict | PARTLY | Register `EDER-F-0202` at `604b20de79cc64ce3e7434e71e1501d946d04ae0` |
| A7-034 | (a) the 25 confirmed HIGH ratings entered; (b) ARCH-FREEZE assessment of the 12 unrated rows, reason per row, and the assessed ratings entered | (a) all 25 are HIGH in the register. (b) is not complete: of the 12 rows, D-0177 is now HIGH and D-0393 LOW (`severity_rating_log.jsonl`, delegated ruling), and 10 are still UNRATED. D-0079, D-0178, D-0428 and N-0002 are assessed with reasons (P30 section 7: LOW, LOW, MEDIUM, INFO) and not applied. D-0179, D-0204 and D-0518 need new evidence before a rating is possible (P30). D-0206, D-0236 and D-0459 have only a 2026-12-08 UNRATED log entry each (not re-verified against current code; the claim no longer matches the ledger row; the ledger row was not found), so each needs a current claim before it can be rated | PARTLY | `arch_freeze_program/eder_triage/EDER_AGENT_FOLLOWUP_RECORD_AFS_W2_03_P30.md` section 7; register |
| A3-002 | Freeze SHA, then the acceptance matrix regenerated at it | The freeze SHA exists (M3). The matrix was not regenerated: its header keeps `AUDIT_BASELINE_SHA` `a0624e28ff77b061e83f3e10aab4c2a9083ee1b4` and says it is not regenerated from the checklist; only status cells moved | PARTLY | `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` header |
| A7-035 | Freeze SHA, then snapshot registers regenerated or retired at it (122 stale entries) | The freeze SHA exists. Snapshot labels were added; register `EDER-F-0214` is a delegated exception and says the 122 entries were not individually closed | PARTLY | Register `EDER-F-0214` at `3e1a49f3fe`; `AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md` lines 115-122 |
| A3-014 | Freeze SHA and an independent review of the re-pinned COMPAT-X and STATE-X closed-world counters and classifications at it | The freeze SHA exists. No independent review of the COMPAT-X or STATE-X counters at M3 was found; the counters recomputed at M3 in the AFS-W6-13 table are ROADMAP-REPLAY-X counters | PARTLY | `ARCH_FREEZE_SHA_LADDER.md` row M3; `arch_freeze_program/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md` |
| A3-030 | A broad ENT-AUDIT-X / EVOL-X FULL and FREEZE gate run at an exact closure SHA, then independent acceptance | FULL 91/91 at M3 (certifying run) and a FREEZE gate run 52692153793 at M3 with exit 0, 91 entries, 0 findings; the independent audit verdict is PASS_SCOPED. M3 is the closure SHA: the ladder makes `FREEZE_CERTIFICATION_SHA`, equal to M3, the single consumer SHA for L3 FREEZE and ECAP section 2.C. Disclosed: no run at the publication revision (DF-308) and the ENT-AUDIT-X closure preflight fails (DF-307). Not found: an independent verdict that the scoped ENT-AUDIT-X acceptance and the EVOL-X closure satisfy this finding | PARTLY | `ARCH_FREEZE_SHA_LADDER.md` rules line (`FREEZE_CERTIFICATION_SHA`); `arch_freeze_program/w7_records/AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md` (acceptance and gate); `arch_freeze_program/w8_records/AFS_W8_02_CERTIFYING_RUN_RECORD.md`; `arch_freeze_program/w8_records/AFS_W8_03_INDEPENDENT_AUDIT.md` item 7 |
| A6-001 | ENT-AUDIT-X owner confirmation that the A6-002 and A6-006 decisions (OD-REM-07) settle this row | No confirmation was found in the ARCH-FREEZE records; node `PT-E03` still names an A6-006 blocker | STILL BLOCKED | `arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md` row PT-E03 |

## Counts

- SETTLED: 0.
- PARTLY: 7 (A4-011, A7-023, A7-034, A3-002, A7-035, A3-014, A3-030).
- STILL BLOCKED: 6 (A7-008, A7-010, A7-014, A7-015, A7-018, A6-001).

No row is SETTLED, so the accounting files and their builder are unchanged.

## Questions settled by existing records (no Operator question)

- M3 is the closure SHA of A3-030: `ARCH_FREEZE_SHA_LADDER.md` makes `FREEZE_CERTIFICATION_SHA`, equal to M3, the
  single consumer SHA for L3 FREEZE and ECAP section 2.C. Commit `1d6173e62b18d0bd141855d4ae7a4a98a6f75312` is the
  closure publication, a separate rung.
- The OPD-15 clean replay of A3-004 part 2 is a question of evidence, not a reserved decision. Runs 52233897973
  (`FRZ-BND-01`, `FRZ-BND-05` and the `FRZ-PRD-07` unit node) and 52758776104 (the `FRZ-PRD-07` qualification files,
  exactly M3) are judged together by the independent verdict on `ECS-S5-28` part 2.
- The promotion under `OD-AF-112` point 8 satisfies the promotion half of OPD-15 only. The record does not name
  OPD-15, waive the replay or name a SHA. The replay half is the point above.

## Open for the Operator

- The delegated exception of 2026-12-18 does not count as the D-2 decision. Its own rulings file says the two Operator
  lines "are not a row-specific acceptance". The five A7 gaps are met by their own criteria (below), or by one
  item-specific D-2 question that lists each finding, its owner and its reopening condition. A4-011 has its own ruling
  on split ownership (OD-AF-35 O1) and needs only document facts; A7-035 needs the snapshot registers regenerated or
  retired at M3.

## What each A7 criterion still needs

The criteria are those of `W4_ACCOUNTING.jsonl`, confirmed by the ARCH-FREEZE orchestrator on 2026-12-14 (not an
Operator decision). For all five the accountable owner is ARCH-FREEZE, which records the closing evidence and the
disposition; ECS-S3-09 then updates the row.

| Finding | Still needed | Owner (consulted) |
|---|---|---|
| A7-008 | For each of GAP-TEN-SEM-854, GAP-FRZ-IMPACT, GAP-LAYER-L9 and GAP-LOCAL-UNTRACKED: closing evidence at a named SHA (a test, gate or audit record, not a text statement) and a recorded owner | ARCH-FREEZE (EBH-7 owner) |
| A7-010 | For each deferred EBH-7 obligation: a named receiving owner and a record in which that owner received it | ARCH-FREEZE (EBH-7 and DUP-X owners) |
| A7-014 | For each of the 43 open PDC gap rows: its own re-verdict by a reader who did not write the PDC-X evidence; an accepted exception needs a D-2 decision | ARCH-FREEZE (PDC-X owner) |
| A7-015 | For each exception-terminated deferral chain: recorded owner stage and reopen condition; F-D7-20 re-rated | ARCH-FREEZE |
| A7-018 | For each of the seven queued HIST items: a recorded reassignment to an open owner, or commit and evidence that it is done | ARCH-FREEZE (ARCH-FREEZE owner program) |

## What the campaign can do alone

"Yes" means documentation or an independent review inside the campaign, without a new test run. It does not include
recording a closing, changing an ARCH-FREEZE file, register or status: those stay with their owner.

| Open point | Campaign alone? | What is done or who is needed |
|---|---|---|
| A3-004 part 2 verdict | Yes, on the two recorded runs | Independent `ECS-S5-28` part 2 verdict. A replay asked by that reviewer is a test run. Matrix or finding state: ARCH-FREEZE |
| A6-004 part (b) | Partly | Per-criterion view of the 42 PASS rows and its review: yes. A missing check, or closing the finding: ARCH-FREEZE |
| A3-030 | Yes, the verdict | Independent verdict on the recorded M3 runs; disposition recorded by ARCH-FREEZE |
| A3-014 | Yes, the review, if the counters at M3 can be read without a test run (not checked) | Independent review of COMPAT-X and STATE-X counters and classifications at M3 |
| A7-014 | Partly | Per-row review: yes. Rows that need a test or a D-2 exception: ARCH-FREEZE or Operator |
| A7-008, A7-010, A7-015, A7-018 | No | The campaign can prepare the facts. Owners, receipts, reassignments and closings: ARCH-FREEZE; an accepted limitation: Operator |
| A4-011 | No | The text can be drafted. The owner-document edit and the closing: ARCH-FREEZE, under its post-freeze policy |
| A7-023 | No | The register condition asks for the M3 assignment audit (PT-Q13): ARCH-FREEZE |
| A7-034 | No | Register entries and the missing evidence: ARCH-FREEZE |
| A3-002, A7-035 | No | Matrix regeneration and snapshot registers at M3: ARCH-FREEZE |
| A6-001 | No | ENT-AUDIT-X owner confirmation: ARCH-FREEZE program, or an Operator decision |
| 12 blocked surfaces of `ECS-S7-04` | No | PT-Q results, surface tasks or a decision replacing OPD-07: Operator and ARCH-FREEZE |
| Independent verification of the `ECS-S7-04` table and of the Campaign C dossier | Yes | Separate verifier sessions |
