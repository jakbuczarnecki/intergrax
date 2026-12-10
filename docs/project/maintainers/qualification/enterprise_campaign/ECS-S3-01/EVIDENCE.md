# ECS-S3-01 evidence: STATE-X support module residue

Verification class V-GATE, V-DSP. Gap class G-EVD. Existing Code First (I-9): no product or catalogue change was needed.

## 1. Catalogue vs accepted verdict (row by row)

Accepted verdict: `docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`
(rows FRZ-STA-01..08, FRZ-REC-01..10, STATE-X CLOSED / independently accepted) and
`STATE_X_FINAL_CURRENT_HEAD_CERTIFICATION.md` (SX-F01..F20; FRZ-STA/REC all PASS).
Catalogue: `PRIMARY_FRZ_CRITERION_EVIDENCE` (`tests/qualification/state_x/_state_x_final_support.py`) and
`CURRENT_STATE_X_FAMILY_IDS` (`tests/qualification/state_x/inventory.py`).

Computed by `tests/qualification/enterprise_campaign/s3_01/test_ecs_s3_01_state_x_residue.py`
(`comparison_rows`, 18 criterion rows plus the 20 family ids). Result: 0 disagreements; no catalogue edit.
A seeded disagreement and a missing row are reported by the same function (`test_a_seeded_disagreement_and_a_missing_row_are_reported`).
The EC-10 test `test_state_x_catalog_matches_accepted_verdict.py` (status only) stays and agrees.

## 2. Restore claim backing

- Existing real restore: `test_r5_q10_task_checkpoint_sqlite_operator_restore_round_trip`
  (`_r5_backup_restore_qualification_tests.py`, collected via `test_state_x_r5_backup_restore.py`): save, snapshot file, newer save, restore the file, reopen, compare.
- Added for the ECS-S1-08 durable module: `test_real_restore_of_durable_replay_stores`
  (`SQLiteRunRecordStore` and `SQLiteReplayArtifactStore`): write, close, snapshot, write a later run, close, restore the snapshot, reopen, compare; the post-snapshot run is absent (`ReplayRunNotFoundError`).

## 3. EQOA-A3-018 disposition

Matrix row (`EQO_A_REM_MASTER_FINDING_MATRIX.jsonl`, LOW, EVIDENCE_DEFICIENCY, owner STATE-X, NOT_STARTED) is
**CLOSED_WITH_EVIDENCE at the base revision of this PR** by sections 1 and 2: catalogue and verdict agree row by row (tested), and the restore claim has passing real-restore tests. The matrix file itself is outside this item's write set and is not edited; the orchestrator records the disposition (EQO-W4-02 split row).

## Commands

| Command | Result |
|---|---|
| `uv run pytest tests/qualification/enterprise_campaign/s3_01 tests/qualification/state_x/test_state_x_catalog_matches_accepted_verdict.py tests/qualification/state_x/test_state_x_final_r1_closed_world.py tests/qualification/state_x/test_state_x_r5_backup_restore.py -q` | exit 0 (75 passed); recorded with `igx_goal test-record` |
