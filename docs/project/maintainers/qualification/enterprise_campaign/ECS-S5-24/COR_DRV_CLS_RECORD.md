# ECS-S5-24 (WB10): COR, DRV, CLS record

## COR

Update: the correction is now delivered by #1659 (`609ff979b`), which added the same entry and replaced the discovered inventory by a committed snapshot. This branch took development's `_trace_x_p6_restart_resume_classification.py` (merge `edab59073`) and dropped its own entry; only the negative test below stays. The text below describes the original finding and the branch-local fix as first made.

Defect (A2-019): `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py` had no row for `applications/local_workspace_application/host/source_scope_authority.py`, so `q02`, `q08`, `q11` failed. Evidence for the class: the file defines a guard that calls `require_granted(task)` and forwards `resume_checkpoint` and `restore_existing_execution` unchanged to the inner canonical `HostTaskExecutionPort`; it neither restores nor resumes itself, as with the sibling LKW host composition files (`A_CANONICAL_RESUME`, listed file by file). `D_SANCTIONED_NON_RESUMABLE` does not fit because resume arguments pass through. Fix: one exact-path override (no prefix, so a new LKW sibling stays `G_UNCLEAR`). Location is under `tests/`; publication tier: ordinary change (`tests/qualification/` is not in `protected_paths.yaml`). No gate was relaxed, no counter edited, nothing skipped.

Negative test: `test_txp6_lkw_source_scope_guard_is_classified_file_by_file` in `tests/qualification/trace_x/test_trace_x_p6_restart_resume_directory_prefix.py` (guard path is `A_CANONICAL_RESUME`; the sibling path `.../host/source_scope_other.py` stays `G_UNCLEAR`).

| Step | Command | Result |
|---|---|---|
| Before fix (test added, classifier unchanged) | `uv run pytest tests/qualification/trace_x/test_trace_x_p6_restart_resume_directory_prefix.py -q --tb=line` | 1 failed, 2 passed |

## DRV

Cmd 3 (`EVIDENCE.md`): the three P6 files after the fix: 22 passed, 1 skipped (adversarial bundle needs `TRACE_X_P6_PASS1=1`; same skip as at the run revision, not a pass; closed by the Pass 1 session below). The pin did not move during the item (origin/development stayed `b7cc95a8b` for the run). The correction is test-only, so the P5, P4 R5 and STATE-X results of cmd 1 are unaffected.

## DRV addendum (amendment 01, run revision `0d71b7212`)

The P6 adversarial bundle skip is closed by the documented Pass 1 session: with `TRACE_X_P6_PASS1=1`, 97 passed (cmd 5); then the bundle file alone: 3 passed, 0 skipped (cmd 6). A2-030: DUP-X 7 files, 44 passed (cmd 4). No further correction was needed and no gate was changed. These runs are at the revision after the COR change, so they also cover it.

## DRV addendum 2 (amendment 02, run revision `4ea772180`)

On the merged revision with development's classifier: P6 closed-world, directory-prefix and NT-07 files 22 passed (cmd 7); Pass 1 session 97 passed (cmd 8); bundle alone 3 passed, 0 skipped (cmd 9). DUP-X was not repeated; the check is in `EVIDENCE.md`.

## CLS

Not closed. AUD is not written by the producer; see `INDEPENDENT_VERDICT.md`. Conditions naming FCS or the product-final revision are closed later by ECS-S6-01 and ECS-S7-*. A2-030: outcome `EXACT_BLOCKER` (see DIS): DUP-X is a completed requalification (44 passed); the lost historical artefacts are not recovered (blocker, owner ARCH-FREEZE); ROADMAP-REPLAY-X (the ECS-S5-36 run at `7b85af7ae` is not current here; ECS-S5-30 / ECS-S5-31 / ECS-S6-01) and EBH-7 are blockers (directory profile; settled by a completed CI full run on the joint revision that collects `tests/qualification/ebh_7`, ECS-S6-01, or Operator mode; `ci-run` has no `ebh7_p3_l3` profile and CI full run 48957395618 had its gate-tests job cancelled); 
