# ECS-S2-01 re-pin RP11 - ledger rows for the D6-11 product delta

Made by the implementer of ECS-S5-13-D6-11. This is not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, classifier source or
`COMPAT_EXACT_DELTA.json` changed. One test helper changed: `_without_p27_rows_for` in
`test_roadmap_replay_x_row_head_freshness.py` now also drops RP11 rows that re-pin a batch path, as it already does for
later P27 and AFS-W7 rows, so the RP6 and RP7 negatives still remove every row of their path (commit `e4fbb6e62f`; no
assertion changed).

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp11_prod_delta.py`.
Row head: `2b9088e2b6101a5723d1564778888bedaa722c4c`, the last product commit of D6-11; it contains the other two,
`ff56e98fb3` and `1eee6571bd` (seven product paths).

| Path |
|---|
| `intergrax/applications/_shared/application_security_wiring.py` |
| `intergrax/contracts/middleware_hook_semantics.py` |
| `intergrax/runtime/nexus/context/context_manager.py` |
| `intergrax/runtime/nexus/execution/graph_executor.py` |
| `intergrax/runtime/nexus/uaep/uaep_executor.py` |
| `intergrax/runtime/security/defense_plugin.py` |
| `intergrax/runtime/security/tenant_scope.py` |

## Commands and exit codes

All with `uv run --no-sync python -m pytest ... -q`, without xdist. Logs under `.tmp/session/d6-11/`.

| Run | Files | Head | Result |
|---|---|---|---|
| Replay, before the RP11 rows | `tests/qualification/roadmap_replay_x` (whole directory) | `ff56e98fb3` | exit 1, 13 failed, 384 passed |
| Freshness, before the helper change | `test_roadmap_replay_x_row_head_freshness.py` | `34bf34138f` | exit 1, 2 failed, 14 passed (RP6 and RP7 negatives) |
| Replay | `test_ec03_prod_delta_disposition.py` | `54eb56599a` | exit 0, 331 passed |
| Replay | `test_roadmap_replay_x_b6_r2_reconciliation.py` | `54eb56599a` | exit 0, 8 passed |
| Replay | `test_roadmap_replay_x_closure_counter_integrity.py` | `54eb56599a` | exit 0, 8 passed |
| Replay | `test_roadmap_replay_x_mechanical_exit_gates.py` | `54eb56599a` | exit 0, 16 passed |
| Replay | `test_roadmap_replay_x_repin_window.py` | `54eb56599a` | exit 0, 10 passed |
| Replay | `test_roadmap_replay_x_row_head_freshness.py` | `54eb56599a` | exit 0, 16 passed |
| Replay | `test_roadmap_replay_x_scoped_path_net_zero.py` | `54eb56599a` | exit 0, 8 passed |

## Publication condition

The row head must stay reachable from `development` after publication: merge by merge commit, not squash. Otherwise
the freshness gate reports `row_head_unavailable` unless the object is present and the blob is equal.
