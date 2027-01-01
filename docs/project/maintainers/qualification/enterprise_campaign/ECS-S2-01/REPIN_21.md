# ECS-S2-01 re-pin RP21 - the repairs FIXR and FIXS

Made by the implementer, not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, scanner, classifier source or
allowlist changed. Branch `ecs-s2-01-rp21`, from `4aa203fd8b01706ac9ca4514873dcefd3f76987b`.

## Product change

Since the RP20 row head `a2c74305842d7836cc53727bb5c894a4339af6a4`: `7ce2f8f84c` and `f6ab7100b2` (FIXR),
`947b70e615` and `3650c5d35c` (FIXS).

One product repair belongs to this re-pin: `af2952782b`. The Linux certification Dockerfile of the Local Workspace
application copied and listed three of the six agents the application depends on. A test was written first and failed
(1 failed), then the Dockerfile was repaired; the certification test file, the platform proof contract tests and the
dependency model tests then gave 83 passed, 1 skipped. The agents depend on no further workspace member. The commit
also carries the formatting of the whole test file required by the pre-commit gate. No image was built and no lock
changed, so the in-image `uv sync --frozen` is unverified.

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp21_prod_delta.py`, 35 path-exact rows, one for every path
under `intergrax/`, `agents/` and `applications/` that differs from `a2c7430584`, tests under those roots included,
row head `af2952782b308222b5a9986695c5335666c2b981`. `_without_p27_rows_for` also drops RP21 rows (no assertion
changed).

## Publication condition

The row head and `878edcfddc` (J reuse citations) must stay reachable from `development` after publication: merge by
merge commit, not squash.
