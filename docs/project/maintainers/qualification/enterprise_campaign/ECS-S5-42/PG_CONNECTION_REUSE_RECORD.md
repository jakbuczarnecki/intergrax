# PostgreSQL document store connection reuse (ECS-S5-34-PGC)

## Defect

The document store opened and closed one physical connection for every operation
(`client.py` used `provider.connection()` per method; `close()` did nothing).

Physical Docker run of 2026-12-31, PostgreSQL 16.6 on port 5434, code `b2ffb31304`:

- DIST-SCALE-X P3 batch: 9 passed, 1 failed. `wl_03_hot_key_contention.py` failed with
  `psycopg.OperationalError ... Address already in use (0x00002740/10048)`.
- About 49 minutes after the container started, `pg_stat_database.sessions` for the test database was 131164.
- At one moment, during the later P4 batch, 9282 sockets for port 5434 were in TIME_WAIT. The Windows
  dynamic port range has 16384 ports.

The two counts were not taken at the instant of the failure. They support port exhaustion as the cause;
they do not measure it at that instant.

## Design

- `PostgreSQLConnectionProvider(reuse_idle_connections=True)`, set by the document store only. Every other
  caller of the provider still opens one connection per use, as before. `intergrax/runtime/execution` is
  unchanged.
- At most 4 idle connections per provider (one DSN, one schema). Borrowing never blocks: with no idle
  connection a new one is opened, so the provider does not limit concurrency. A connection has one borrower
  at a time. The document store itself runs almost all operations under one lock
  (`document_store/postgresql/client.py`), so a borrow check or a rollback blocks that whole store instance
  for up to its deadline.
- On return: rollback, under the same deadline as the check below; on expiry the connection is closed and
  the caller's result or exception is unchanged. A connection that is closed, broken, in autocommit, cannot be rolled back, or whose
  block raised is closed.
- Before reuse, `DISCARD ALL` proves the server answers and resets session state; `search_path` is then set
  as on every use. A connection that fails here is closed, the other idle ones too, and a fresh one is
  opened. No statement or commit of a caller is ever sent twice; a lost acknowledgement stays uncertain.
- The check is bounded by the DSN's `connect_timeout` (or `PGCONNECT_TIMEOUT`; minimum 2 s), else 10 s.
  Against a silent server the worst case is that limit plus the connect of the replacement.
- Automatic prepared statements are off on reused connections, so the reset cannot invalidate any.
- Idle age is at most 60 s. `close()` of the store closes idle connections and those returned later by
  operations then in flight. Garbage collection closes idle connections. A forked child neither reuses nor
  closes its parent's connections.

## For operators

Each store instance now keeps up to 4 server connections open between operations (more while more
operations run at once). Size `max_connections` for the number of store instances. Each reuse costs one
extra round trip (`DISCARD ALL`), and reads also send a rollback.

## Limits

- There is no background timer: an unused store keeps its idle connections past 60 s until its next use,
  `close()` or garbage collection.
- The bounds are constants, not configuration.
- Server-side session idle limits shorter than 60 s only cause a replacement on the next use.

## Tests

- Red on the previous code: the store test opened 251 connections for 250 operations (expected 1).
- New, no live database: `document_store/test_postgresql_connection_reuse.py` (1),
  `relational_store/test_postgresql_connection_reuse.py` (18),
  `relational_store/test_postgresql_connection_reuse_libpq.py` (1; real psycopg against an in-process
  wire-protocol stub).
- One run of these with the existing PostgreSQL unit files of both folders, the autonomous and
  collaborative work platform-reuse files and the restart-durability file, `-m "not network"`:
  94 passed, 5 deselected.

## Review follow-up (V5, V7)

- V5: the rollback on return had no time limit; a server silent after a successful read hung the caller.
  Red: the libpq stub test did not finish within 10 s.
- V7: `close_idle_connections()` between the borrow and the generation read, or between the generation
  check and the append, left one idle connection open. The generation is now read before the borrow and
  checked again after the append. Red: two new tests found the connection open.
- Still unbounded, as before: the caller's own statements, commit and rollback inside its block.

## Not run

- No PostgreSQL server was contacted. The physical DIST-SCALE-X rerun is not done and not claimed.
- The 5 deselected tests need a live server.
- mypy (not installed in this worktree environment).
