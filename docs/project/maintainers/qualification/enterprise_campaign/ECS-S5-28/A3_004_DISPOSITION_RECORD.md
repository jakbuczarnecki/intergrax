# ECS-S5-28: finding EQOA-A3-004 (HIST-85) disposition record (C-DSP, V-DSP)

Revision: `development` @ `a29a917f6f77e3c02090a482ebbffa93dfcfdb6d`. Specification: `ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S5-28 (gap class G-EVD).
This is a producer record. It is not an independent audit; the V-AUD is arranged separately by the orchestrator. It changes no product code, no FRZ row, no matrix and no register, and takes no decision.

## 1. What A3-004 claims

- Matrix row (`eqo_closure/EQO_A_REM_MASTER_FINDING_MATRIX.jsonl`, line 10): `EQOA-A3-004`, MEDIUM, `EVIDENCE_DEFICIENCY`, owner `HIST campaign / ARCH-FREEZE`, impact `CONDITIONS_ARCH_FREEZE`, status `PLANNED`, related `EDER-F-004`, revalidation required. Closure criterion: `CLOSED_WITH_EVIDENCE` on `TRAIN_PIN` or a post-FCS integrated SHA.
- Claim: the HIST-85 worker dispositions were not independently re-judged.

## 2. Evidence at the revision

Commands run in this worktree at the revision above:

| Command | Result |
|---|---|
| `wc -l .../campaign_a/shards/A3/hist85.jsonl .../hist85.findings.jsonl` | 33 sample rows; 3 finding rows |
| `sha256sum .../campaign_a/shards/A3/hist85.jsonl` | `571c75849d39e1a3945fc9c0faf8104e62813d67013a640ef0d7fc91e208451f` |
| `grep -E "FRZ-BND-05\|FRZ-PRD-07\|FRZ-BND-01" .../campaign_a/A3/hist85_sample.md` | the three disputed rows, with the independent judgments below |
| `grep -nE "FRZ-(BND-05\|PRD-07\|BND-01)\b" docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` | all three rows read `OPEN` (missing independent PASS at freeze SHA; promotion tickets T-B7-PROMOTE-BND, T-B7-PROMOTE-PRD) |

Findings of the evidence set (already in the repository; this task re-read and bound them to the revision):

- Independent sample (`campaign_a/A3/hist85_sample.md`): 33 rows (all 19 worker `VALID_SCOPED_PASS_CANDIDATE` rows plus every 5th of the other 66). Agreement 30/33.
- Disagreements: FRZ-BND-05 (independent `QUALIFICATION_GAP`, E3: the mapped gate tests import direction only, not sanctioned composition); FRZ-PRD-07 (independent `UNDETERMINED`, E2: P2-C partial, P2-B not replayed); FRZ-BND-01 (independent `VALID_SCOPED_PASS_CANDIDATE`, E3: the downgrade rested on a gate red later fixed by product batch C1).
- Prior dispositions in `eqo_closure/c/A3-004/` (`EVIDENCE.md`, `CLOSURE.md`, wave 11): `DISPOSITIONED_NOT_CLOSED`. The three rows are not closed. Targeted replay `EQO-C-04` is recorded `BLOCKED` (`eqo_closure/runs/c/C04_BLOCKED_RECORD.md`: exit 1, 47 failed, 395 passed at `TRAIN_PIN` `28c27cb8`).
- The three rows carry the acceptance-matrix status `OPEN` at this revision, so no FRZ row changed since the sample.

## 3. Disposition (C-DSP)

| Item | Disposition | Evidence link |
|---|---|---|
| EQOA-A3-004 part 1: independent re-judgment of the HIST-85 worker dispositions | Delivered (the 33-row independent sample, 30 agree), bound to the revision by the commands in section 2. Producer view, awaits V-AUD. | section 2 |
| EQOA-A3-004 part 2: the three disagreeing rows (FRZ-BND-05, FRZ-PRD-07, FRZ-BND-01) | EXACT BLOCKER (not a disposition) | section 4 |

## 4. Exact blocker

- Missing input: an independent targeted replay of the three rows on a clean, integrated revision, then Operator promotion of the rows (`T-B7-PROMOTE-BND`, `T-B7-PROMOTE-PRD`); the `EQO-C-04` replay failed at `TRAIN_PIN` on product and train drift and was not re-run.
- Owner: HIST campaign / ARCH-FREEZE (promotion is Operator-reserved).
- Unblocks it: the ARCH-FREEZE ladder (G2, R, FCS not set at this revision, see `ARCH_FREEZE_SHA_LADDER.md`) and a replay at that revision.
- The matrix closure criterion (`CLOSED_WITH_EVIDENCE` on `TRAIN_PIN` or a post-FCS integrated SHA) is unmet. The finding stays `PLANNED`; this record changes neither matrix nor register.

Counts: 1 finding, 2 parts, 1 delivered, 1 blocker, 0 unaccounted, 0 double.
