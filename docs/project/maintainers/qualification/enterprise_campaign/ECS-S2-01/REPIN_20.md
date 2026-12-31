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

## Publication condition

The row head must stay reachable from `development` after publication: merge by merge commit, not squash.
