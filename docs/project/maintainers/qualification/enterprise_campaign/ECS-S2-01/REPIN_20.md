# ECS-S2-01 re-pin RP20 - the repairs FIXM, FIXN, FIXO, PGC, FIXP, PGS, RMQ and FIXQ

Made by the implementer, not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, scanner, classifier source or
allowlist changed. Branch `ecs-s2-01-rp20`, from `a2c74305842d7836cc53727bb5c894a4339af6a4`.

## Product change

Since the RP19 row head `f9c5ff33cf61a20f8095060cdb5e6def1c85281e`: `fcb2f4adbd` (FIXM), `ed25e05f5a` (FIXN),
`4ec6618661` (FIXO), `0027b77839` (PGC), `0fc32793ef` (FIXP), `e07946b0d1` and `678965f6b9` (PGS),
`4cfecd0d04` (RMQ) and `02d9f31373` (FIXQ). This re-pin changes no product code.

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp20_prod_delta.py`, fifty path-exact rows, one for every
path under `intergrax/`, `agents/` and `applications/` that differs from `f9c5ff33cf`, tests under those roots
included, row head `a2c74305842d7836cc53727bb5c894a4339af6a4`. `_without_p27_rows_for` also drops RP20 rows (no
assertion changed).

## TRACE-X and COMPAT-X

TRACE-X: no registry entry names a changed file; nothing changed.

COMPAT-X: no counter changed (raw 7649, remainder 7648, exclusions 5510, surfaces 2139, legacy-projected 2042,
fingerprint `c3197abb...6456`). One file failed once: the PGS repair moved three internal wire calls of
`intergrax/runtime/long_running/postgresql_task_checkpoint_store.py` down by 34 lines (`model_dump` 240 to 274 and
345 to 379, `model_validate` 916 to 950; same code). Their three exclusion ids in
`tests/fixtures/compat_x/repin_pdc_x_p7_delta.json` were updated. No surface and no shim was added.

## Register

Rows 446 to 474: FIXED 171, DISPOSITIONED 155, EXACT_BLOCKED 111, OPEN_EC 37. Builder `--check` current. Details in
`ECS-S5-42/CROSS_CUTTING_REGISTER_RECORD.md`, section ECS-S5-42-RP20.

## Runs

Implementer runs, not a witness PASS; Windows, the worktree `.venv`, no xdist, through
`scripts/hooks/igx_bounded.py`. Files are split in `ls` order.

| Name | Files | Revision | Result | Seconds |
| --- | --- | --- | --- | --- |
| rp20-tx1 | TRACE-X 1-15 | `8806dccc76` | 315 passed | 208 |
| rp20-tx2 | TRACE-X 16-29 | `8806dccc76` | 285 passed | 1381 |
| rp20-tx3 | TRACE-X 30-43 | `8806dccc76` | 143 passed | 113 |
| rp20-cx1 | COMPAT-X 1-9 | `8806dccc76` | 166 passed | 1897 |
| rp20-cx2 | COMPAT-X 10-18 | `8806dccc76` | 1 failed, 130 passed | 237 |
| rp20-cx3 | COMPAT-X 19-27 | `8806dccc76` | 139 passed | 1152 |
| rp20-replay | replay ledger files without the freshness gate, `s5_32` register, `s5_27` closure | `8806dccc76` | 504 passed | 274 |
| rp20-cx2b | `test_compat_x_pdc_x_p7_repin_delta.py` | `8806dccc76` plus the fixture fix | 26 passed | 38 |

Not run: the freshness gate `test_roadmap_replay_x_row_head_freshness.py` (two more branches land before it); unit,
application and architecture tests; the witness files.

## Publication condition

The row head must stay reachable from `development` after publication: merge by merge commit, not squash.
