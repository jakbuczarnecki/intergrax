# ECS-S2-01 re-pin RP19 - the compose edit of ECS-S5-42-FIXK

Made by the implementer, not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, scanner, classifier source or
allowlist changed. Branch `ecs-s5-42-fixk`.

## Product change

Since the RP18 row head `fa1087beec4d9fc53c3cf33bf36ee1c9720795cf` one path under `intergrax/`, `agents/` and
`applications/` differs: `applications/local_workspace_application/docker/file-watcher-e2e.compose.yml`, changed by
`f9c5ff33cf61a20f8095060cdb5e6def1c85281e`. The gate takes every path under those three roots, with no file type filter, so
the compose file needs a row. This re-pin changes no product code.

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp19_prod_delta.py`, one path-exact row, row head
`f9c5ff33cf61a20f8095060cdb5e6def1c85281e`. `_without_p27_rows_for` also drops RP19 rows (no assertion changed).

## Publication condition

The row head must stay reachable from `development` after publication: merge by merge commit, not squash.

## Runs

Implementer runs, not a `witness=PASS` claim. Windows, `.venv` interpreter of the worktree, no xdist, every test run
through `python scripts/hooks/igx_bounded.py run --name <name> --limit <seconds> -- <venv python> -m pytest <files> -q`.
Both runs were made on the committed state `63a5949c116561fb0d933f14ac50859c37378f2b`.

| Name | Files | Result | Seconds |
|---|---|---|---|
| `fixk-rp19-replay` | the six other replay ledger files, `s5_32/test_ecs_s5_42_register.py` and `s5_27/test_ecs_s5_27_campaign_b_closure.py` | 504 passed | 226 |
| `fixk-rp19-freshness` | `test_roadmap_replay_x_row_head_freshness.py`, limit 9000 | 16 passed | 3277 |

Not rerun for this re-pin: the other qualification suites (STATE-X, TRACE-X, COMPAT-X), the unit, application and
architecture tests, including the witness test file of the row.
