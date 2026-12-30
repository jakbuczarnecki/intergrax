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
