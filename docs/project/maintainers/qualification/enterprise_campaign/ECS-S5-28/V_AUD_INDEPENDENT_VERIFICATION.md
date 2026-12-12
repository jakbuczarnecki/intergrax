# ECS-S5-28: independent verification (V-AUD) of the A3-004 disposition record

Verifier: igx-implementer sub-agent, independent of the producer of `A3_004_DISPOSITION_RECORD.md` (PR #1472 @ eb2326330). Specification: `ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S5-28 (acceptance: "A3-004 carries an evidenced disposition verified independently"; evidence V-DSP, V-AUD).
Revision verified: `origin/development` @ `b1eac1bef7977975ae23fb06dbd4eee38db40ac9` (descendant of the producer's revision `a29a917f6`). This record edits no producer record, register, status or decision.

## Commands (all run in this worktree, targeted)

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `git rev-parse origin/development` after `git fetch origin development` | 0 | `b1eac1bef...` |
| 2 | `git merge-base --is-ancestor a29a917f6f77e3c02090a482ebbffa93dfcfdb6d HEAD` | 0 | producer revision is an ancestor |
| 3 | `sed -n 10p .../eqo_closure/EQO_A_REM_MASTER_FINDING_MATRIX.jsonl` | 0 | row is `EQOA-A3-004` (fields below) |
| 4 | `wc -l .../shards/A3/hist85.jsonl .../hist85.findings.jsonl` | 0 | 33 and 3 |
| 5 | `sha256sum .../shards/A3/hist85.jsonl` | 0 | `571c75849d39e1a3945fc9c0faf8104e62813d67013a640ef0d7fc91e208451f` |
| 6 | `grep` of the three FRZ ids in `hist85_sample.md` | 0 | 3 rows, `Agree=False`, classes and levels as claimed |
| 7 | `grep -nE "FRZ-(BND-05\|PRD-07\|BND-01)\b"` in `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` | 0 | all three rows `OPEN`; tickets `T-B7-PROMOTE-BND` / `T-B7-PROMOTE-PRD` |
| 8 | `grep -c` of `"agree": true/false` in `hist85.jsonl`; `PASS_CANDIDATE` / `EVERY_5TH_OF_REST` in sample | 0 | 30 true, 3 false; 19 and 14 |
| 9 | read `eqo_closure/c/A3-004/{EVIDENCE,CLOSURE}.md`, `runs/c/C04_BLOCKED_RECORD.md`, `ARCH_FREEZE_SHA_LADDER.md` | 0 | see table |
| 10 | `git diff --stat a29a917f6 HEAD -- docs/project/maintainers/qualification` | 0 | 20 files, all additions (no cited evidence file modified) |

## Verdict table

| # | Claim in the producer record | Verdict | Basis |
|---|---|---|---|
| 1 | Matrix line 10 is EQOA-A3-004, MEDIUM, EVIDENCE_DEFICIENCY, owner HIST campaign / ARCH-FREEZE, CONDITIONS_ARCH_FREEZE, PLANNED, related EDER-F-004, revalidation required, closure criterion on TRAIN_PIN or post-FCS SHA | CONFIRMED | cmd 3 |
| 2 | "Claim: the HIST-85 worker dispositions were not independently re-judged" | CONFIRMED_SCOPED | The matrix row holds no such text (only "Disposition pending EQO-W3/W4/X."); the claim is a fair reading of `c/A3-004/EVIDENCE.md`, not a quote of the matrix |
| 3 | 33 sample rows; 3 finding rows; sha256 `571c7584...451f` | CONFIRMED | cmds 4, 5 |
| 4 | Sample = all 19 worker PASS_CANDIDATE rows plus every 5th of the other 66; agreement 30/33 | CONFIRMED | cmds 6, 8 (19 + 14 = 33; 30 agree) |
| 5 | FRZ-BND-05: independent QUALIFICATION_GAP, E3, gate tests import direction only | CONFIRMED | sample row |
| 6 | FRZ-PRD-07: independent UNDETERMINED, E2, P2-C partial, P2-B not replayed | CONFIRMED | sample row |
| 7 | FRZ-BND-01: independent VALID_SCOPED_PASS_CANDIDATE, E3, downgrade rested on a gate red later fixed by product batch C1 | CONFIRMED | sample row (worker class was QUALIFICATION_GAP) |
| 8 | Prior disposition `DISPOSITIONED_NOT_CLOSED`; three rows not closed | CONFIRMED | `c/A3-004/CLOSURE.md` |
| 9 | EQO-C-04 replay `BLOCKED`: exit 1, 47 failed, 395 passed at TRAIN_PIN `28c27cb8` | CONFIRMED | `C04_BLOCKED_RECORD.md` (pin `28c27cb896d0...`) |
| 10 | The three rows read `OPEN` in the acceptance matrix at this revision | CONFIRMED | cmd 7 |
| 11 | "so no FRZ row changed since the sample" | CONFIRMED_SCOPED | `OPEN` is consistent with no promotion, but status alone does not prove no change; the sample baseline is `258bbf6a`, not the revision. Not contradicted by cmd 10 |
| 12 | G2, R, FCS not set; ladder in `ARCH_FREEZE_SHA_LADDER.md` | CONFIRMED | ladder lines 26-28 (NOT SET) |
| 13 | Closure criterion unmet; finding stays PLANNED; no matrix or register change | CONFIRMED | matrix row `PLANNED`; cmd 10 shows no register/matrix edit |
| 14 | Part 1 delivered (independent 30/33 sample bound to the revision); part 2 is an EXACT BLOCKER, not a disposition; counts 1/2/1/1/0/0 | CONFIRMED_SCOPED | Arithmetic and classification hold. "Bound to the revision" holds because cited files are unchanged between `a29a917f6` and the verified head (cmd 10); the sample itself dates from baseline `258bbf6a` |
| 15 | Record is a producer record, not an independent audit | CONFIRMED | its header says so; this file is the independent step |

## Overall verdict

CONFIRMED_SCOPED. No claim is REJECTED. Every factual claim re-derives at the verified revision; two wording corrections apply (rows 2 and 11) and one scope note (row 14). The disposition is evidenced as: part 1 delivered, part 2 an exact blocker. A3-004 is not closed and stays `PLANNED`.
