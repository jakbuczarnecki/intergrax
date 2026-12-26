# ECS-S2-01 re-pin RP11 - ledger rows for the D6-11 product delta

Made by the implementer of ECS-S5-13-D6-11. This is not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, classifier source or
`COMPAT_EXACT_DELTA.json` changed.

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp11_prod_delta.py`.
Row head: `1eee6571bd051952372b316a5bd84d3f93f7a0c1`, the second change commit of D6-11; it contains the first,
`ff56e98fb3` (seven product paths).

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
RESULT_ROWS

## Publication condition

The row head must stay reachable from `development` after publication: merge by merge commit, not squash. Otherwise
the freshness gate reports `row_head_unavailable` unless the object is present and the blob is equal.
