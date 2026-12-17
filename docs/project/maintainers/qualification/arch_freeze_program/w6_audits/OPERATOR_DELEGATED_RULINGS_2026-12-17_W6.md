# Operator delegated rulings on W6 audit findings, 2026-12-17

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (stage W6; items AFS-W6-01, AFS-W6-03, AFS-W6-08).

## Delegation

Verbatim Operator chat, 2026-12-17: "wybierz autonomicznie wszystkie rekomendowne opcje"

English gloss: "choose all the recommended options autonomously".

The rulings below are the recommended options as the orchestrator offered them, accepted by this delegation.

## Accepting authority

The Operator, by delegation, signed by the Operator's merge of the PR that adds this record. Accepted only by the Operator's merge of this PR. Until that merge no ruling in it is accepted.

This record does not itself change any verdict. The independent auditor applies these rulings in an addendum to the affected verdicts; only that addendum changes a verdict status.

## Rulings

### R-W6-08

- Question: the HIST-85 sample re-judging produced 9 disagreements (BND-05, CTR-01, CTR-02, CTR-06, PLG-01, REL-07, REL-09, REL-10, TYP-01). Is the sample bar met for ENT-AUDIT-X closure?
- Ruling (as offered): the 9 HIST-85 re-judging disagreements are accepted as covered by their existing WP-4 CODE_FIX rows / Appendix C2 entries (defects present at baseline, not new regressions); the sample bar is ruled met for ENT-AUDIT-X closure on that basis. ENT-AUDIT CHANGED-SINCE rerun with extras PASS 31/31 stands.
- Evidence: `docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_08_INDEPENDENT_VERDICT.md` (PR #2165).
- Consequence: W6-08 ENT-AUDIT-X NOT CLOSED -> CLOSED, subject to the auditor addendum.

### R-W6-03-F03

- Question: how is finding F-03 closed?
- Ruling (as offered): F-03 is closed by accepting the new independent audit as the artifact.
- Evidence: `docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_03_INDEPENDENT_VERDICT.md` (PR #2162).
- Consequence: W6-03 TOOL-LIFE-X CONDITIONAL -> CLOSED, subject to the auditor addendum (together with R-W6-03-F04).

### R-W6-03-F04

- Question: is the narrowing of TOOL-LIFE-X criteria 7/8 via OD-EC7 approved?
- Ruling (as offered): the narrowing of TOOL-LIFE-X criteria 7/8 via OD-EC7 is approved.
- Evidence: `docs/project/maintainers/qualification/TOOL_LIFE_X_R4_OD_EC7_RECORD.md`.
- Consequence: W6-03 TOOL-LIFE-X CONDITIONAL -> CLOSED, subject to the auditor addendum (together with R-W6-03-F03).

### R-W6-03-WL7

- Question: what is the DIST-SCALE-X ceiling, given that the 4 h soak was not run?
- Ruling (as offered): the DIST-SCALE-X scoped ceiling is the WL-7 1 h evidence; the 4 h (14400 s) soak is formally recorded as NOT PROVEN (not waived as proven, not claimed).
- Evidence: `docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_03_INDEPENDENT_VERDICT.md` (PR #2162).
- Consequence: W6-03 DIST-SCALE-X NOT CLOSED -> CLOSED at the scoped 1 h ceiling, with the 4 h soak NOT PROVEN, subject to the auditor addendum.

### R-W6-01-A6

- Question: how is the A6-006 semantic run, which needs vendor keys, handled in the omega run set?
- Ruling (as offered): A6-006 semantic run (needs vendor keys) is formally excluded from the W6-01 omega run set at this freeze (scope exclusion, not a PASS); the rest of omega W00..W35 is prepared by an executor with a preregistered manifest/charter and runners, heavy cases run in Operator mode or CI heavy profiles.
- Evidence: AFS-W6-01 omega run set (manifest and charter to be produced by the executor under W6-01).
- Consequence: W6-01 scope excludes A6-006; the exclusion is a scope exclusion, never a PASS, and is not claimed as one.

## Status

No verdict, register row or decision register entry is changed by this file. Statuses change only through the independent auditor's addendum after the Operator's merge of this PR.
