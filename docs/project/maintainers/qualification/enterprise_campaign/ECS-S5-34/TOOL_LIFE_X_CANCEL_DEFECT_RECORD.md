# ECS-S5-34 (TOOL-LIFE-X): lost cancel during a bounded PostgreSQL fetch

This record changes no disposition, requirement or qualification status and grants no `PASS`.

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34.

## Defect

`tests/unit/tools/providers/test_tool_life_x_l3_physical_postgresql_qualification.py::test_pg_bounded_query_cancel_during_streamed_fetch` failed in 2 of 4 earlier runs on native PostgreSQL 17.6 (`assert cancel_error is not None`). Those earlier runs are reported by the coordinator; their logs are not part of this record.

## Cause (shown by a server-free RED test)

`_PostgreSQLRelationalStore.fetch_query_bounded` streams through a named cursor with `itersize = 1`, so every row is its own `FETCH` statement. `cancel_backend` only called `conn.cancel()`. PostgreSQL ignores a cancel that arrives while no statement runs, so a cancel landing between two `FETCH` statements is lost and the query runs to the end.

RED: 7 new unit tests use a fake connection whose `cancel()` only records the request (as the server does between statements) and a hook that fires between two rows. Against the unmodified adapter (`aa63f4585`) 5 of them failed with `DID NOT RAISE QueryCanceled` (21 others passed; the two that passed on the old code are the negative tests "no cancel without a fetch" and "stale cancel", which must hold before and after). With the fix: 26 passed in the file.

## Fix (commit `4b72515465cc4ada3af62ff52c9ffe7bd81f90b9`)

`intergrax/integrations/providers/relational_store/postgresql/adapter.py`:

- A lock guards `_bounded_fetch_active` and `_cancel_requested`. `cancel_backend` still calls `conn.cancel()` (needed for a running statement, `fetch_all`, `pg_sleep`); if a bounded fetch is active it also sets `_cancel_requested`, under the lock.
- The row iterator checks the flag per row and raises `psycopg.errors.QueryCanceled` (the error the physical tests and the server-side cancel produce; no caller in `intergrax/` catches a different type).
- Fetch start clears the flag; fetch end (in `finally`, after the cursor is closed) reads and clears it under the same lock. So a cancel with no fetch in progress cannot cancel a later fetch, and a cancel after the fetch ended is not issued against it.
- A cancel that arrives after the last row but before return wins: the fetch ends with `QueryCanceled`, the result is discarded.
- Transactions are unchanged: an adapter-owned `READ ONLY` transaction is rolled back on cancel; a caller-owned transaction is neither committed nor rolled back. The connection is reusable afterwards (tested).

Transaction state after `QueryCanceled` (TLX-C-F2, remark F2 of the independent verdict; producer statement, not a verdict): a caller must not assume the transaction state after `QueryCanceled`. Checked against `adapter.py` (`_raise_if_cancel_requested` raises the error from the row iterator; `conn.cancel()` is the separate server signal): when the flag raises it between two `FETCH` statements, the server saw no error and a caller-owned transaction stays usable; when the server cancels a running statement, a caller-owned transaction is aborted on the server and needs a rollback by its owner. Both outcomes surface as the same `psycopg.errors.QueryCanceled`, so the type does not tell which one happened. The adapter neither commits nor rolls back caller-owned state in either case; the caller owner decides, for example by rolling back.

Residual limit: `conn.cancel()` is a signal sent through a separate connection. A server-side signal sent for a fetch that was already ending cannot be recalled, so in theory it could reach a statement that follows. The lock only guarantees it is not issued after the fetch ended. Not observed in any run below.

## Runs

Native PostgreSQL 17.6 on Windows (`x86_64-windows`), throwaway cluster, local trust auth, `127.0.0.1:5435` only, data directory under `.tmp/` of the worktree, `INTERGRAX_POSTGRESQL_DSN=postgresql://postgres@127.0.0.1:5435/postgres`. psycopg from the existing extra `integrations-postgresql`. **Outside the locked Docker PostgreSQL 16.6 profile**: different major version, no container; not evidence for that profile. The service on 5432 and the cluster on 5434 were not touched. The cluster was stopped and its data directory deleted afterwards.

Revision `4b72515465cc4ada3af62ff52c9ffe7bd81f90b9`, clean tree.

| Run | Result |
| --- | --- |
| single test, runs 1 to 20 | 20 passed, 0 failed |
| whole file (19 tests) | 19 passed in 23.63 s |

SHA-256 (first 16 hex) of the logs: single 1 `cf2df8f12176145e`, 2 `54f23a2be0e67495`, 3 `97cc30b40c186d53`, 4 `668df33613f893b9`, 5 `a96c25c925c787be`, 6 `32d4f05cc8e719fe`, 7 `868193e8e52561e0`, 8 `1932ec90a99d843d`, 9 `51a715ffa68ae702`, 10 `45c99f917fb1d79a`, 11 `877828f1208927a1`, 12 `d24776d3e722bdc5`, 13 `e41efe84d0fdea58`, 14 `731ef6e5105fa531`, 15 `5720cb776b608f99`, 16 `45c99f917fb1d79a`, 17 `028e1cb6894d5f33`, 18 `bc7a262a962a5900`, 19 `a718792f8fedd2af`, 20 `5ec1846189677922`; whole file `951448f817c90fea`. Logs are under `.tmp/runs2/` (not committed).

Additional runs on the same code before ruff format was applied to the two files (same logic, discarded as the formal series): 20 single runs 20 passed, whole file 19 passed in 19.36 s. No failure occurred in any run. No pre-fix physical reproduction was run by this session, so the 2-of-4 failure rate is not re-measured; the cause rests on the server-free RED test and the PostgreSQL cancel semantics.

## Same pattern elsewhere (reported, not fixed)

- `intergrax/integrations/providers/relational_store/sqlite/adapter.py` has `fetch_query_bounded` but no `cancel_backend`, so there is no cancel to lose.
- No other `cancel_backend` implementation exists under `intergrax/`; `relational_store_execution_adapter.py` only calls `fetch_query_bounded`.

## Roadmap replay

This production change adds a path to the ROADMAP-REPLAY-X unscoped delta (`tests/qualification/roadmap_replay_x`). Known; those files are not edited here.
