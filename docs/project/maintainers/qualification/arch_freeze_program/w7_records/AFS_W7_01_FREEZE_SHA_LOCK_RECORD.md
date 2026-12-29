# AFS-W7-01 Freeze SHA lock record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-01, legacy refs T-B7-LOCK, T-B7-LOCK-FREEZE-SHA). Evidence class: V-DEC.

## Locked freeze SHA

`IMPLEMENTATION_SHA` = M3 = `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0`.

The same SHA is already locked as `FREEZE_CERTIFICATION_SHA` and `TEST_EXECUTION_SHA` in `docs/project/maintainers/qualification/ARCH_FREEZE_SHA_LADDER.md` (AFS-W6-12). This item changes only the `IMPLEMENTATION_SHA` row of that ladder, from `TBD at T-B7-LOCK-FREEZE-SHA | OPEN` to the M3 SHA with status `LOCKED`. No other ladder row is changed. No new decision row or decision file is created.

## V-DEC basis

Register row `OD-AF-14` in `docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` (line 98), quoted by field:

- Decision: "M3 (EBH-7 final pin) = FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA, with two rulings."
- Basis: "The Operator approved option A (chat 2026-12-18, reply "tak" to "Czy zatwierdzasz opcję A?", orchestrator session 2507f248-c217-445f-bb9b-cff9fc52ab09): (1) M3 `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0` (product tree = G2 `bcb445293091656b47c22d6589b23398c0c23666`; pin record AFS_W6_11_M3_PIN_RECORD.md, #2192; EBH-7 L3 replay run 50301552995 PASS) = FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA; (2) the known-red criterion "no FIX row" means "no open FIX row" (all 37 FIX rows are FIXED); (3) ruling R-W6-03-F03 (an AI auditor satisfies RM@499 independence) extended to SKILL-X, EVOL-X, MCP-SERVER-X, PDC-X and the EBH-7 independent B6 audit at M3."
- Record: `arch_freeze_program/operator_decisions/OD-AF-14-M3-2026-12-18.md`
- Date: 2026-12-18
- Linked item: MEP-AF2 v2.1 M4
- Status: **DECIDED**

Landed by PR #2194 (merge `5dd2dc44606690db055f31d7c0bec79d87bd8985`). OD-AF-14 point (1) fixes M3 as the freeze certification SHA; this record applies the same SHA to `IMPLEMENTATION_SHA`, the last freeze-SHA ladder row that was still TBD at the lock ticket.

M3 pin record: `docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_11_M3_PIN_RECORD.md` (product tree of M3 equals G2).

## Ancestry proof

Run in the item worktree, HEAD at run time `143271056042c20b65dc78a349b087dafe6cdd77` (tip of `origin/development` after `git fetch origin development`):

`git merge-base --is-ancestor 26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0 origin/development` -> exit code 0 (M3 is an ancestor of development).

## AFS-W2-02 documentation residuals

Source: `docs/project/maintainers/qualification/AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md` (summary table and "Operator items"; last changed by #1778). Status per batch as stated there:

| Batch | Status in the closure record |
|---|---|
| D01 (PT-D01) | CLOSED (hunks H01-H22) |
| D03 (PT-D03) | CLOSED by decision on 2026-12-13 with 29 published files; three scan-held digests recorded as lost (register row AF-PKG2-D10) |
| D04 (PT-D04) | CLOSED (16 of 16 hunks) |
| D05 (PT-D05) | CLOSED |
| D06 (PT-D06) | CLOSED as documentation (11 of 11 hunks); the retention period (AF-PKG-D7) is an open Operator decision, not a documentation hunk |
| D07 (PT-D07) | CLOSED (36 of 36 hunks) |
| D08 (PT-D08) | CLOSED (4 of 4 hunks) |
| D12 (PT-D12) | CLOSED (5 of 5 files) |
| E00 (PT-E00) | CLOSED |
| E01 (PT-E01) | CLOSED |
| E03 (PT-E03) | Documentation CLOSED; three named non-documentation items stay open |

Result: all ten documentation batches (D01, D03, D04, D05, D06, D07, D08, D12, E00, E01) are CLOSED and the documentation part of E03 is CLOSED, so the documentation residuals of AFS-W2-02 are closed.

Stated plainly, outside the documentation acceptance and not worked here (ACCEPTANCE FIRST):

- E03 / DP-66: `.github/` automation (finding A6-006 stays partly open); `.github/workflows/` is Operator tier.
- E03: the `ENT_AUDIT_X_GATE_MATRIX` skip.
- E03: any certifying run (see AFS-W7-02).
- D06: the retention period of the platform proof store (`AF-PKG-D7`) is an open Operator decision.

The closure record itself notes that the status of the FRZ-DOC rows stays OPEN until the independent PASS at the freeze SHA; this record does not change that.

## Relock under OD-AF-14A (2026-12-18)

The lock above is kept as history. `IMPLEMENTATION_SHA` in `docs/project/maintainers/qualification/ARCH_FREEZE_SHA_LADDER.md` is relocked to M3' = `4ca3faaa6c935424ecfb4ac027ae6222317cb412`; `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0` stays in the ladder row as superseded history text.

- Basis: OD-AF-14A (ratified by PR #2201, merge `e716f29dfa`), which supersedes OD-AF-14 point 1.
- Product tree: identical to G2 `bcb445293091656b47c22d6589b23398c0c23666`; `git diff --quiet bcb44529 4ca3faaa -- intergrax agents applications scripts .github pyproject.toml uv.lock` -> exit code 0.
- Executable diff `26e8fa20..4ca3faaa`: three test files from #2198 (`tests/qualification/enterprise_campaign/campaign_b_omega/__init__.py`, `tests/qualification/enterprise_campaign/campaign_b_omega/run_campaign_b_omega.py`, `tests/unit/campaign_b/test_campaign_b_omega_manifest.py`); all other changed files are documentation, records and manifests.
- FULL run 50333804756: success at 4ca3faaa (as stated in the Operator brief; not re-verified here).
- L3 replay run 50340215596: PASS at 4ca3faaa (as recorded in the M3' pin record).
- Ancestry: `git merge-base --is-ancestor 4ca3faaa HEAD` -> exit code 0 at relock time.
- Related re-bind: `arch_freeze_program/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md` references to M3 are re-bound to M3' with a relock note.

## Lock at M3 `af686cd497310f2133eae49caac86428a2a77546` (AFS-W7-01-P409, 2026-12-29)

**State of AFS-W7-01 at this M3: MET. The lock is delegate-pinned, not ratified by the Operator.** The sections above are history. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-01). This record covers the lock only: no certifying run, no FRZ row PASS, no ENTRY, admission or CLOSED.

No lock record of its own was found for the T4 round (`277d417a70050850833c078bab1818be92d36145`); its lock was the ladder row, now superseded history.

| Acceptance or input | State | Basis |
| --- | --- | --- |
| Locked SHA = M3 | MET | [`ARCH_FREEZE_SHA_LADDER.md`](../../ARCH_FREEZE_SHA_LADDER.md) rows `IMPLEMENTATION_SHA`, `FREEZE_CERTIFICATION_SHA`, `TEST_EXECUTION_SHA` and `M3` name `af686cd4` (`LOCKED`, AFS-W6-12-P407, under OD-AF-51); this record edits no ladder row |
| AFS-W2-02 documentation residuals closed | MET | Section "AFS-W2-02 documentation residuals" above: the documentation batch statuses are a completion state of `AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md`, not a measurement bound to a SHA. The items listed there as outside the documentation acceptance are not claimed closed. FRZ-DOC row verdicts are separate (AFS-W7-11) |
| Input AFS-W6-12 | present | [M3 pin record](../AFS_W6_11_M3_PIN_G9_RECORD.md) |
| Input AFS-W5-07 | present | OD-AF-25, [PFP activation record](../../AFS_W5_07_PFP_ACTIVATION_RECORD.md); effect after M3 is verified by AFS-W8-01, not here |
| Input AFS-W2-03 | present | `eder_freeze_counters.py --check` run for this record: exit 0, 1073 rows, partial 0, `freeze_ready: true` |

AFS-W6-13 is not a dependency of this task and is PENDING at this M3 ([predecessor table](../w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md)).
