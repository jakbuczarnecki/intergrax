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

## TRACE-X and COMPAT-X

All green. No counter, exclusion id or pinned value moved, and no fixture changed.

## Register

Rows 474 to 480; FIXED 171 to 181; DISPOSITIONED 155 and EXACT_BLOCKED 111 unchanged; OPEN_EC 37 to 33. Detail:
section ECS-S5-42-RP21 of `ECS-S5-42/CROSS_CUTTING_REGISTER_RECORD.md`.

## Runs

| Name | Files | Revision | Result | Seconds |
|---|---|---|---|---|
| rp21-tx1 | TRACE-X files 1-15 | `bb30810f01` | 315 passed | 128 |
| rp21-red | the new certification Dockerfile test, before the repair | `bb30810f01` plus the uncommitted test | 1 failed (expected) | 15 |
| rp21-unit | certification, platform proof contract and dependency model tests | `bb30810f01` plus the uncommitted repair | 83 passed, 1 skipped | 84 |
| rp21-unit2 | certification test file after formatting | as committed in `af2952782b` | 18 passed | 21 |
| rp21-tx2 | TRACE-X files 16-29 | `5f287bbd86` | 285 passed | 1164 |
| rp21-tx3 | TRACE-X files 30-43 | `5f287bbd86` | 143 passed | 60 |
| rp21-cx1 | COMPAT-X files 1-9 | `5f287bbd86` | 166 passed | 1262 |
| rp21-cx2 | COMPAT-X files 10-18 | `5f287bbd86` | 131 passed | 163 |
| rp21-cx3 | COMPAT-X files 19-27 | `5f287bbd86` | 139 passed | 783 |
| rp21-replay | replay ledger files without the freshness gate, s5_42 register test, s5_27 closure tests | `5f287bbd86` | 504 passed | 195 |
| rp21-gate | row-head freshness gate | `5f287bbd86` | 16 passed | 2902 |

The commit that adds these results changes this record only.

## Publication condition

The row head and `878edcfddc` (J reuse citations) must stay reachable from `development` after publication: merge by
merge commit, not squash.
