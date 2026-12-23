# AFS-W7-05-P45: natural alignment source freeze requalification

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

Date: 2026-12-23. Author: AFS-W7-05 implementer (a reading of the diffs, not an independent audit).

## What was red

`test_model_matrix_qualification.py::test_source_freeze_passes_on_repository` (whole file at `274d3fd38b`: 1 failed, 25
passed). The model matrix verifier chains to `verify_natural_alignment_source_freeze`; its check `r4r5 semantic blob
drift` failed on two blobs, so `group:O1`, `gate:O1` and `gate:R4.R5` failed with it. Every controlled alignment (R4.R4)
and every R6 check passed, so `model_matrix/data/source_freeze_baseline.json` is left unchanged.

## What the baseline claims

As recorded in `AFS_W2_08_P40_MODEL_MATRIX_FREEZE_RECORD.md`: it pins sources only and holds no model run, verdict or
artifact digest. Re-recording moves the pin to the current sources and carries no live qualification result.

Statement: no live model run (R4.R5 natural or R6 multi-model) has been re-executed for this change. The conclusions
below come from reading the diffs and the call path, not from a rerun.

## Dispositions

Recorded head of the previous baseline: `0d9b8dd7ca5d414fc025a3da0bda9146655744f2`.
`git log 0d9b8dd7ca..HEAD` over the two drifted blobs lists exactly these four commits.

Call path used for "effect on the qualification": the scenario builds a `ScenarioExecutionRequest` and
`execute_scenario_task` runs one fresh `Task` once, with no long-running option, checkpoint, resume or human pause.

| Commit | Blob | Change | Recorded review | Effect on the qualification |
|---|---|---|---|---|
| `008513a0e6` (PR 1999) | `graph_executor.py` | syncs the execution tree to the task after recording a resumed child | PR 1999 review PASS at `1fe972db38`; replay-X disposition in `_afs_w3_22_p27_prod_delta.py` | none: the branch needs a historical entry, which only a resume has |
| `ee26249512` (PR 2051) | `graph_runner.py` | removes the long-running checkpoint in `_handle_graph_failure` | replay-X disposition in `_afs_w3_22_p27_prod_delta.py` (the PR body has no review section) | none: only a failed graph of a long-running task |
| `a49ce3dd0f` (PR 2219) | `graph_runner.py` | types `decision_exposure_session` and drops exact-type guards | PR 2219 review PASS at `a4d02ed3f1`; replay-X disposition in `_afs_w7_prod_delta.py` | none: `nexus_loop.py` assigns only that type or `None` |
| `8f22371805` (AFS-W7-05-P21) | `graph_runner.py` | passes `task` to `resolve_continuation_id_for_execution` | DF-115 row; replay-X disposition in `_afs_w7_prod_delta.py`; row 195 of `EE_FINAL_EXECUTION_CORE_DRIFT_REVIEW.md`; no independent PR review yet (package PR 2299, not merged) | none: only the continuation id of a human pause |

## Re-recorded values

Written by `write_natural_alignment_source_freeze_baseline`, line endings kept LF:

- `graph_executor.py` content hash `30c8dd26...` to `753f71d2...`;
- `graph_runner.py` content hash `77ac97fa...` to `84640629...` (the hash the controlled alignment baseline holds);
- `semantic_fingerprint` follows those two blobs; `repository_head_sha` `0d9b8dd7ca` to `274d3fd38b`.

The other 30 blobs did not change.
