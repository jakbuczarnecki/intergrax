# ECS-S5-24 (WB10): COR, DRV, CLS record

## COR

Defect (A2-019): `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py` had no row for `applications/local_workspace_application/host/source_scope_authority.py`, so `q02`, `q08`, `q11` failed. Evidence for the class: the file defines a guard that calls `require_granted(task)` and forwards `resume_checkpoint` and `restore_existing_execution` unchanged to the inner canonical `HostTaskExecutionPort`; it neither restores nor resumes itself, as with the sibling LKW host composition files (`A_CANONICAL_RESUME`, listed file by file). `D_SANCTIONED_NON_RESUMABLE` does not fit because resume arguments pass through. Fix: one exact-path override (no prefix, so a new LKW sibling stays `G_UNCLEAR`). Location is under `tests/`; publication tier: ordinary change (`tests/qualification/` is not in `protected_paths.yaml`). No gate was relaxed, no counter edited, nothing skipped.

Negative test: `test_txp6_lkw_source_scope_guard_is_classified_file_by_file` in `tests/qualification/trace_x/test_trace_x_p6_restart_resume_directory_prefix.py` (guard path is `A_CANONICAL_RESUME`; the sibling path `.../host/source_scope_other.py` stays `G_UNCLEAR`).

| Step | Command | Result |
|---|---|---|
| Before fix (test added, classifier unchanged) | `uv run pytest tests/qualification/trace_x/test_trace_x_p6_restart_resume_directory_prefix.py -q --tb=line` | 1 failed, 2 passed |

## DRV

Cmd 3 (`EVIDENCE.md`): the three P6 files after the fix: 22 passed, 1 skipped (adversarial bundle needs `TRACE_X_P6_PASS1=1`; same skip as at the run revision, not a pass; closed by the Pass 1 session below). The pin did not move during the item (origin/development stayed `b7cc95a8b` for the run). The correction is test-only, so the P5, P4 R5 and STATE-X results of cmd 1 are unaffected.

## DRV addendum (amendment 01, run revision `0d71b7212`)

The P6 adversarial bundle skip is closed by the documented Pass 1 session: with `TRACE_X_P6_PASS1=1`, 97 passed (cmd 5); then the bundle file alone: 3 passed, 0 skipped (cmd 6). A2-030: DUP-X 7 files, 44 passed (cmd 4). No further correction was needed and no gate was changed. These runs are at the revision after the COR change, so they also cover it.

## CLS

Not closed. AUD is PENDING; the independent verdict must bind to the run revision. Conditions naming FCS or the product-final revision are closed later by ECS-S6-01 and ECS-S7-*. A2-030: the historical artefacts stay `CONFIRMED_EVIDENCE_GAP`; DUP-X is re-run (44 passed); EBH-7 is an exact blocker (directory profile, Operator mode or CI); ROADMAP-REPLAY-X belongs to ECS-S5-36.
