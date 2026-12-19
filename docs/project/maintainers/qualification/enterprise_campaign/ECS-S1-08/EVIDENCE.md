# ECS-S1-08 evidence: durable tenant-bound run record and replay stores

Base revision: `a3ca484201a870039925a07d756c21c3fc34400a` (development). Verification class V-PROD, V-GATE.

## Finding (I-9, Existing Code First)

The owner mechanism already exists: `intergrax/runtime/replay/sqlite_replay_store.py`
(`SQLiteRunRecordStore`, `SQLiteReplayArtifactStore`; stdlib `sqlite3`; explicit path and tenant;
typed errors). It is already classified in the STATE-X catalogue
(`tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py`,
key `path:intergrax/runtime/replay/sqlite_replay_store.py`, `outside_state_x`).
No product defect was found, so no product change was made and no red-before-fix test exists
(Q3 applies to corrections only). The item delivers proof:
`tests/qualification/enterprise_campaign/s1_08/test_ecs_s1_08_durable_replay_stores.py`.

## Commands and exit codes

| Command | Exit |
|---|---|
| `uv run pytest tests/qualification/enterprise_campaign/s1_08 tests/unit/runtime/replay/test_sqlite_replay_store.py tests/qualification/state_x/test_state_x_final_r1_closed_world.py -q` | 0 (51 passed) |
| V-GATE negative: catalogue key renamed to `..._SEEDED.py`, then `uv run pytest tests/qualification/state_x/test_state_x_final_r1_closed_world.py -q` | 2 (`unclassified durable mechanisms: [path:intergrax/runtime/replay/sqlite_replay_store.py]`); change reverted |

Logs (not committed): `.tmp/proof/ecs-s1-08/run.log`, `.tmp/proof/ecs-s1-08/negative.log`.
`igx_goal test-record` was refused for the sub-agent (stale lease: owner 080f74d3 epoch 1), so the result is recorded here only.

## Acceptance mapping

- Typed errors for foreign tenant, unknown run, unreadable row, use after close: `test_typed_negatives`.
- Reopen round trip: `test_reopen_round_trip`.
- Empty tenant and missing or in-memory path fail at construction; no defaults: `test_empty_tenant_fails_at_construction`, `test_missing_or_in_memory_path_fails_at_construction`, `test_no_default_path_or_tenant`.
- STATE-X listing and closed-world gate exit 0: `test_durable_module_is_classified_in_state_x` and the gate run above.

Out of scope: wiring into the GCA host (ECS-S1-09/S1-12). Known limit: a duplicate run id raises
`sqlite3.IntegrityError` (not a domain type); it is not among the item's listed negatives.
