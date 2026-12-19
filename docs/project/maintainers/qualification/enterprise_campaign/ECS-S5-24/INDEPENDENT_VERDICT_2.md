# ECS-S5-24 (WB10) - independent verdict 2 (AUD, on the correction)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (row ECS-S5-24 and block ECS-S5-15 .. ECS-S5-26; section 1.8; C-DSP).

## Checked head

PR 1656, branch `ecs-s5-24-wb10`, head `ef52f7d1c92cf740d5d8ad9b54f8b019bdb82bb3` (matches the expected head after `git fetch`; local branch `verify-s5-24-v2`). I produced nothing in this item. Limits: same model family and repository tooling as the producer; judged from files, git and `gh` read calls only.

## Result

**PASS overall.** Points 1 to 5 pass; the notes below are not blocking. The item's acceptance wording is "every routed finding has a disposition or an exact blocker", so an exact blocker satisfies it, although section 1.8 says a blocker is not a disposition.

| # | Point | Verdict |
|---|---|---|
| 1 | Each finding settled with one disposition or an exact blocker | PASS (notes M1, M2) |
| 2 | Factual statements in the correction are true | PASS (notes M3, L1) |
| 3 | Records do not contradict each other or the committed verdict | PASS (note L2) |
| 4 | Clauses 1, 2, 4, 5 unchanged since 9f269005e | PASS: verdict 1 still carries them |
| 5 | PR 1656 description is true | PASS |

### 1. Findings and blockers

- A2-019: one disposition, completed requalification after a confirmed defect (delivered by #1659); run 3 results unchanged. The 159/50 remark is true: no file under `tests/qualification/trace_x/` contains the word 159 (grep, empty). PASS.
- A5-012: `REFUTED_AT_REV` is now mapped to "completed requalification" with the old label named as earlier. PASS.
- A2-030: one outcome for the finding, `EXACT_BLOCKER`, with part (a) DUP-X completed (44 passed, reproduced in verdict 1) and three blocked parts. Each blocked part states missing input, owner, revision and unblock route:
  - (b) lost artefacts: input = the 2026-10 zip and 44/480/32 logs; owner ARCH-FREEZE (Operator); revisions checked; route = Operator supplies the files, or reruns. The record itself says reruns replace evidence and do not restore the files, so only the Operator route unblocks the artefacts; the rerun route unblocks the subjects (note M2).
  - (c) ROADMAP-REPLAY-X: input = a run on a current revision with the prod delta since `7b85af7ae` classified; owner ECS-S5-30 and ECS-S5-31; route = those items, then ECS-S6-01. Spec scope: ECS-S5-30 lists ROADMAP-REPLAY-X among the 18 surfaces to classify (NO_PRODUCT_DELTA / TARGETED_REPLAY / FULL_REQUAL_REQUIRED); ECS-S5-31 runs TARGETED_REPLAY surfaces with exit code on an identified revision and binds FULL_REQUAL surfaces to an owner or exact blocker (and "PT-Q gates stay with their ARCH-FREEZE owner; EC binds, never reruns them"); ECS-S6-01 is the joint run on one revision. The owners are real and cover the subject. ECS-S5-36 is correctly not claimed as owner (A5-007 only; its records mention no A2-030).
  - (d) EBH-7: input = a run of the whole `tests/qualification/ebh_7/` directory; owner Operator / ARCH-FREEZE; revisions stated (not run at `d979f9c4c`, `0d71b7212`, `4ea772180`); route = a completed CI full run on the joint revision collecting `ebh_7` (ECS-S6-01) or Operator mode. ECS-S5-30 lists EBH-5/6/7 for classification, ECS-S5-31 binds a full requalification to its owner, ECS-S6-01 is the joint run. Covered. This closes verdict 1's F3.
- F1 and F2 of verdict 1 are resolved: the `CONFIRMED_EVIDENCE_GAP` label is gone, and ROADMAP-REPLAY-X no longer claims an owner that does not carry the finding; ECS-S5-36's run is cited with its revision and limits.

### 2. Facts checked

- ECS-S5-36 `RUN_RECORD.md`: run revision `7b85af7ae`, 82 passed, `tests=82 failures=0 errors=0 skipped=0`, six test files in the junit, six counters 0, `SHA256SUMS` with three digests, merged as `84938b167` (PR 1660). True. The limits (holds only for `7b85af7ae`; expectation of red on later development derived from `git diff`, not run) are in that record and are quoted faithfully.
- `git diff 4cc2afcb9 7b85af7ae` on product paths: empty; the sqlite path `sqlite_provider_invocation_store.py` came from `b7cc95a8b` (AFS-W2-09). All cited commits exist.
- EBH-7: `tests/qualification/ebh_7/` has 42 `test_*.py` files; `ebh7_dir_run.log` 14 failed / 365 passed, `ebh7_dir_run_at_0fc8badd8.log` 16 failed / 341 passed (both tracked); the 625 passed / 9 skipped green CI replay is in `EBH_7_B6_EXTERNAL_AUDIT_HANDOFF.md`; `unit-tests.yml` offers `ebh7_p3_l3`; the `igx_gov` CI-run profile list (`scripts/governance/igx_gov/ci_run.py`) has no `ebh7` entry. CI run 48957395618 is at `4cc2afcb9` with `gate-tests` cancelled and the `ebh7-p03-l3-qualification` job skipped. True. Not verified: that "the package names no test file" and the "F10 regression nodes" statements are exact (not opened; verdict 1 accepted the first).
- Mapping of `REFUTED_AT_REV` to completed requalification: correct under section 1.8 (not a 1.8 term itself).

### 3. Consistency

DIS, `COR_DRV_CLS_RECORD.md`, `EVIDENCE.md` and the register proposals agree on outcome, parts, owners (ARCH-FREEZE; ECS-S5-30 / ECS-S5-31 / ECS-S6-01; Operator / ARCH-FREEZE), counts (44, 82, 22, 97, 3) and revisions. No contradiction with `INDEPENDENT_VERDICT.md`.

### 4. Changes since 9f269005e

Within `ECS-S5-24/` only `COR_DRV_CLS_RECORD.md` (CLS paragraph), `DISPOSITION_RECORD.md` and `EVIDENCE.md` (one sentence) changed. The only non-document file of the PR is still `test_trace_x_p6_restart_resume_directory_prefix.py`, unchanged since verdict 1. The merge of development added product, script and test files (postgresql `adapter.py`, `scripts/gates/not_composed_*`, `prod_q` tests, two `roadmap_replay_x` helper modules, unit tests); none is under `dup_x`, `trace_x` or the P6 classifier, and the P6 classifier helper lists only `postgresql/bundle.py`, not `adapter.py`. Clauses 1, 2, 4, 5 and the A2-019 / A5-012 results at run revision `4ea772180` therefore stand as in verdict 1.

### 5. PR description

`headRefOid` equals the head; "one case added to the test file, no product code changed" matches `gh pr view --json files` (the only non-record file is that test); the A2-019, A5-012 and A2-030 statements match DIS; the FAIL of verdict 1 and the "subject to a separate verdict" sentence are true.

## Tests

None run. No test or classifier file that this item relies on (P6 gate files, `dup_x`, P6 classifier) changed since `9f269005e`. The changed `roadmap_replay_x` helper modules are not relied on (the item runs none of that directory).

## Findings

| ID | Severity | Finding | Smallest repair |
|---|---|---|---|
| M1 | MEDIUM, non-blocking | Parts (c) and (d) name two owners each ("ECS-S5-30 and ECS-S5-31"; "Operator / ARCH-FREEZE"), while section 1.8 speaks of its owner. Each named owner is real and in scope, so the blocker is exact enough for this item's acceptance. | Name the single owner of the run (ECS-S5-31 for ROADMAP-REPLAY-X, or ARCH-FREEZE if the surface is classified PT-Q full requalification) and keep the others as route. Settle it at ECS-S5-30 / ECS-S5-31 / ECS-S5-27. |
| M2 | MEDIUM, non-blocking | Part (b): the unblock route lists the reruns, which by the record's own words do not restore the lost files. | State that only the Operator route restores the artefacts and that the reruns replace the evidence for the subjects. |
| M3 | MEDIUM, non-blocking | The statement that the unscoped-delta gate and counter are "expected red" on later development is dated `16533be31`. At this head, #1664 (`e62ffb538`) added a scoped disposition for the sqlite path (`_afs_w2_09_prod_delta.py`) and the merge also brings a second product path (postgresql `adapter.py`, `f26e37470`). The claim is true at its stated revision, but the "missing input" of part (c) is now partly different at the head. | Re-derive the prod delta since `7b85af7ae` when ECS-S5-30 classifies, or add a dated note. No run is claimed, so nothing is false. |
| L1 | LOW | The A2-019 row has an unbalanced parenthesis after "corrected in COR with a negative test". | Fix the punctuation. |
| L2 | LOW | The DIS AUD row and the CLS paragraph point to `INDEPENDENT_VERDICT.md` without saying its outcome is FAIL (the PR description does). | After this verdict is merged, record both verdicts there (FAIL, then PASS) and update the AUD stage state. |

## Not verified

- `igx_goal`/test reruns (none run, see Tests); the 82 passed of ECS-S5-36 and the 44 of DUP-X were not rerun by me here (DUP-X was reproduced in verdict 1 at `103f0e74e`).
- Whether a CI full run collects `tests/qualification/ebh_7` (the record states it as a condition).
- The statement that the execution package names no EBH-7 test file; the F10 regression-node statement.
- The classification ECS-S5-30 / ECS-S5-31 will make; I only checked that the scope text covers the subject.
