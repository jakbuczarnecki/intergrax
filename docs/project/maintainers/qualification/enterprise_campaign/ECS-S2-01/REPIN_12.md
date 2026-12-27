# ECS-S2-01 re-pin RP12 - ledger rows for the ECS-S5-42-LOW product delta

Made by the implementer of ECS-S5-42-LOW. This is not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, classifier source or
`COMPAT_EXACT_DELTA.json` changed. One test helper changed: `_without_p27_rows_for` in
`test_roadmap_replay_x_row_head_freshness.py` now also drops RP12 rows that re-pin a batch path, as it already does for
RP11 rows, so the earlier negatives still remove every row of their path (no assertion changed).

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp12_prod_delta.py`.
Row head: `10a57c75e78ed91625faf9d3528ee0809108340c`.
Paths: `git diff --name-only 2b9088e2b6 10a57c75e7 -- intergrax` (7); the other gate roots, `agents` and
`applications`, are not part of this package. 6 of the 7 paths have a row; `partial_results.py` has none (below).

| Path | Causing commits |
|---|---|
| `intergrax/applications/_shared/application_security_wiring.py` | `4a1bc1da47` |
| `intergrax/debug/progress_service.py` | `4a1bc1da47` |
| `intergrax/debug/router.py` | `4a1bc1da47` |
| `intergrax/runtime/long_running/checkpoint_resume_validation.py` | `4a1bc1da47` |
| `intergrax/runtime/nexus/tools/invoker.py` | `4a1bc1da47`, `5c928aa23f`, `87e81e48a8`, `dde2caca0c`, `a19fbfdce3` |
| `intergrax/runtime/nexus/uaep/uaep_executor.py` | `eca4b67c5b` (D01) |

Neither RP10 nor RP12 keeps a row for `intergrax/runtime/long_running/partial_results.py`: since `9b0301131e` the
file is byte-identical to `277d417a70`, so the path has no net product diff, and the scoped-delta gate accepts no row
for such a path (`scoped_path_not_in_prod_diff`). The first version of this record had a row in each ledger; both are
removed. The text of the removed RP10 row stays readable in git history.

## COMPAT-X line re-pins made with the product commits

The pinned call text is unchanged; only its line moved.

| Commit | Pin |
|---|---|
| `4a1bc1da47` | `repin_pdc_x_p7_delta.json`: `invoker.py` `model_dump` 1372 to 1379, `model_dump_json` 2568 to 2584 |
| `4a1bc1da47` | `_compat_x_persisted_schema_reconciliation.py`: `checkpoint_resume_validation.py` evidence line 43 to 45 |
| `5c928aa23f` | `repin_pdc_x_p7_delta.json`: `invoker.py` `model_dump` 1379 to 1383, `model_dump_json` 2584 to 2615 |
| `87e81e48a8` | `repin_pdc_x_p7_delta.json`: `invoker.py` `model_dump` 1383 to 1382, `model_dump_json` 2615 to 2607 |
| `dde2caca0c` | `repin_pdc_x_p7_delta.json`: `invoker.py` `model_dump` 1382 to 1446, `model_dump_json` 2607 to 2675 |
| `a19fbfdce3` | `repin_pdc_x_p7_delta.json`: `invoker.py` `model_dump_json` 2675 to 2676 |
| `eca4b67c5b` | `repin_pdc_x_p7_delta.json`: `uaep_executor.py`, five pins, each +11 lines |

No further pin was changed by this record.

## Runs

Run on `42792f5a4c`, one pytest process, 24 files: **5 failed, 740 passed**, 1 warning, 856.90 s.

The files: the replay files other than freshness (with `test_ec03_prod_delta_disposition.py`), the two NPSC-5E
qualification files, `test_partial_results.py`, `test_g6_api.py`, the other row witnesses, eight COMPAT-X files that
read the line pins and two TRACE-X P4 files.

This first run is kept as history: it judged the ledgers with both rows of `partial_results.py`.

All 5 failures have one cause, `scoped_path_not_in_prod_diff:intergrax/runtime/long_running/partial_results.py`
(once for the RP10 row and once for the RP12 row): `9b0301131e` restored the bytes of the DUP-X pin
`a7d83925b3`, so the path has no net product diff and the scoped-delta gate accepts no row for it. An in-memory
evaluation with both rows left out reports no violation. At that commit no row had been removed and no gate changed.

- `test_roadmap_replay_x_b6_r2_reconciliation.py`: `test_r2_reconciliation_clean_at_head`,
  `test_r2_ecap_counter_matches_mechanical_counters`
- `test_roadmap_replay_x_closure_counter_integrity.py`: `test_b6_03_scoped_disposition_valid_at_head`
- `test_roadmap_replay_x_mechanical_exit_gates.py`: `test_replay_x_closure_counters_computed`,
  `test_replay_x_b6_r2_reconciliation_zero`

Not run in this first run: `test_roadmap_replay_x_row_head_freshness.py`.

Runs after the two rows were removed, both on `36815d4574`, one pytest process each:

| Run | Files | Result |
|---|---|---|
| replay gates | `test_roadmap_replay_x_b6_r2_reconciliation.py`, `test_roadmap_replay_x_closure_counter_integrity.py`, `test_roadmap_replay_x_mechanical_exit_gates.py`, `test_roadmap_replay_x_scoped_path_net_zero.py`, `test_ec03_prod_delta_disposition.py` | exit 0: 372 passed, 194.04 s |
| freshness, alone | `test_roadmap_replay_x_row_head_freshness.py` (imports the RP12 ledger module) | exit 0: 16 passed, 3030.51 s |

## Publication condition

The row head must stay reachable from `development` after publication: merge by merge commit, not squash. Otherwise
the freshness gate reports `row_head_unavailable` unless the object is present and the blob is equal.
