# AFS-W5-03 (PT-D09) hunk record: roadmap statements aligned to evidence

> Implementer record. Not a self-certification: independent review is AFS-W5-05. No AUTHORIZE line, no PASS claim, no status cell changed.

- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W5-03).
- File changed: `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` (guard class: see below).
- Source list: [`W5_STATEMENT_HUNK_MAP.md`](W5_STATEMENT_HUNK_MAP.md) section 2 (rows R-01 to R-16), re-measured at the current base. The roadmap was restructured since the map's base SHA (1898 lines now, 2465 then), so every row was re-found by quote, not by line.
- Guard class: `governance/merge_policy/protected_paths.yaml` has no entry for the roadmap or the checklist; the default tier `ordinary` applies. The spec's "protected file" wording is a delivery rule, not a guard entry.

## Hunk count against the planned 36 / 27

The planned "36 hunks, 27 certification statements" has no derivable list in the repository (map section 4). Measured at the current base: 7 hunks (git diff), 7 statement edits in 6 of the 16 map rows; the other 10 rows are already fixed, confirmation-only, a later gate, or left to the deciding authority (R-01, R-04, R-07). The planned figure is not reproduced; it is reported as a variance, not forced.

## Edits (old claim, evidence, new text)

| Row | Old claim | Evidence | New text |
|---|---|---|---|
| R-11 | ARCH-FREEZE entry list repeats "unresolved architecture debt inside frozen scope = 0" twice | the same roadmap row (duplicate clause) | one copy kept; no condition changed |
| R-02 | SKILL-X section status: "external independent review; EC1-EC11 §3.0.4 scope" | §3 SKILL-X row (already replaced the claim: AUD-SKILLX PASS_SCOPED, OD-SKILLX-ACCEPT-2026-11-07, "no such review artefact exists") | section status now carries the same basis: AUD-SKILLX PASS_SCOPED, OD-SKILLX-ACCEPT-2026-11-07, SIGNED_WITH_CONDITIONS, no external review artefact |
| R-03a | TOOL-LIFE-X section status: "external independent review @ baseline SHA" | §3 TOOL-LIFE-X row annotation (AUD-TOOLLIFE CONDITIONAL; AUD-TOOLLIFE2 CONDITIONAL; ECS-S5-42 DS-3 CONDITIONAL; F-03 no review artefact) | section status states the CONDITIONAL audits and that the only recorded acceptance is an external review with no artefact (F-03) |
| R-03b | §5 ledger TOOL-LIFE-X: "external independent review @ baseline SHA" | same annotation, already in the same ledger cell | phrase replaced by "external review described in the reconciliation record, no review artefact in the repository (F-03)" |
| R-09 | EBH-6 §3 row: "independent Protocol 03 B1-B6 PASS" | `EBH_6_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md`, limitation note dated 2026-12-12: auditor identity generic, independence basis not evidenced | "independent" dropped from the claim; "(auditor identity and independence basis not recorded; see the limitation note in the PASS record)" added |
| R-16 | ENTERPRISE-FREEZE-CONTROL-01 ledger row: "22 FRZ-* families / 168 initial OPEN criteria" | matrix Appendix A headings and roadmap counts: 26 families / 225 rows now | "at establishment (current: 26 families, 225 criteria)" |
| R-08 | HARNESS-W4 ledger row carries no pointer to the TOOL-LIFE-X change of W4-C case 3 | EQOA-A5-004 finding evidence (`TOOL_LIFE_X_BATCH_C_STALLED_ABANDONED_RECOVERY_EVIDENCE.md`) | annotation appended, no status change |

## Rows not edited (reason)

| Row | Reason |
|---|---|
| R-01 | ARCH-FREEZE entry list "independent exact-SHA evidence" for SKILL-X, TOOL-LIFE-X, DIST-SCALE-X: both options change gate meaning; reserved decision. Remains open (finding A2-002). |
| R-04 | TOOL-LIFE-X status cell qualifier: the cell already carries the DR-3 annotation (CONDITIONAL audits, no status change); a cell change is a qualification-status decision. |
| R-05, R-06 | Already fixed in the text: the ENTERPRISE-FREEZE-CONTROL-01 row names `AUDIT_A2_015_ENTERPRISE_FREEZE_CONTROL_01.md` and says "agent audit, not a G6/IIAC sign-off". |
| R-07 | Per-cell edits for 31 named stages need an Operator choice (DP-04/05/09 asks for an artefact not supplied); the global caveat stays. |
| R-10 | Already fixed: the DIST-SCALE-X ledger row marks the EBH-5 successor text "historical at this row's publication". |
| R-12 | Later gate (FCS re-measure); the text is consistent. |
| R-13, R-14, R-15 | Confirmation rows, not shown to disagree; not edited. R-14 not checked. |

Re-found, not re-measured end to end: the map's "Not checked" areas remain unchecked.

## Finding disposition (AFS-W5-05 fix pass, F-07)

The six ids the map lists as fixed in part or unconfirmed. Hunk numbers are the edit rows above (R-nn).

| Finding id | Disposition |
| --- | --- |
| A1-003 | unchanged: still true; R-15 is confirmation only, no READY FOR AUDIT row sits under a CLOSED parent (PROD-Q is OPEN for the live slice) |
| A1-013 | unchanged: still true; same basis as A1-003 (R-15) |
| A1-004 | edited (R-11, the L596 hunk: duplicate clause 2 to 1); other instances of the duplicate-clause class were not re-measured |
| A2-011 | deferred: the docs-only SHA rule at the roadmap's L370 was not re-measured per row; carried to AFS-W5-06 re-check |
| A2-014 | unchanged: still true; the stale RFA wording is already fixed in the text (R-05, R-06) |
| A2-039 | deferred: R-13 confirmation only; the "INDEPENDENTLY AUDITED (INTERNAL AGENT CERTIFICATION)" label was not shown wrong and was not compared with the IIAC cell qualifiers; carried to AFS-W5-06 re-check |

The other 28 ids of the PT-D09 list are not listed here: 20 are recorded by the map as already fixed in the text (unchanged); the 8 recorded as not fixed (A2-002, A2-015, A1-021, A2-008, A2-041, A2-048, A2-029, A5-004) are mapped by the map only to the row group R-01 to R-12, not to single rows, and this record does not assign them further. A2-002 is R-01 (deferred, reserved decision). R-14 stays not checked.
