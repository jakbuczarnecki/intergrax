# PostgreSQL checkpoint stores and a missing tenant schema (ECS-S5-34-PGS)

## Defect

With `tenant_schema` naming a schema that did not exist, `PostgreSQLTaskCheckpointStore` created its tables in
`public` and read and claimed rows there. A schema per tenant is the isolation unit, so rows of several
tenants could end up in one set of tables. Found by the physical Docker run of 2026-12-31
(`ECS-S5-34/PHYSICAL_DOCKER_RUN_20261231.md`, branch `ecs-s5-34-dk`).

## Cause

The provider sets `search_path TO <schema>, public` and PostgreSQL skips a missing schema without an error.
The task and decision checkpoint stores, unlike the other PostgreSQL stores, never created their schema.

## Change

- The task checkpoint store creates its schema, under its advisory lock and in the same transaction, before
  its tables. It does so when `<schema>.task_checkpoints` does not exist yet; otherwise the schema exists.
- `ensure_schema_exists` asks `pg_namespace` first and creates only a missing schema, so a role without
  `CREATE` on the database works with a prepared schema. Before creating it takes a transaction advisory
  lock named after the schema and asks again: stores using different keys cannot collide on
  `CREATE SCHEMA IF NOT EXISTS`. Signature and callers are unchanged.
- `tenant_schema = public` sends the same statements as before.

## Decision checkpoint store

`intergrax/runtime/execution` is a frozen baseline and is unchanged. Its only product composition point,
`open_postgresql_decision_checkpoint_store` in `intergrax/runtime/persistence/postgresql_opens.py`, now
ensures the schema before building the store. No product code calls this opener today (only qualification
harnesses). Code that constructs `PostgreSQLDecisionCheckpointPersistence` directly still does not create
the schema (`_ensure_schema` in `postgresql_decision_checkpoint_persistence.py`): its table then lands in
`public`. Connections used only for queries create no schema.

## Compatibility

Rows written to `public` while the schema was missing are no longer read once the schema exists. Nothing is
moved or deleted. When the task checkpoint store is about to create its table in the schema and
`public.task_checkpoints` holds rows, it logs one warning naming schema and table. This covers a schema it
just created and one that another store on the same schema created earlier. A `public` installation beside
tenant schemas is legitimate, so the store does not refuse to start. There is no warning for
`decision_checkpoints` or for `public` tables that the role cannot read; an operator upgrading such an
installation should look at `public`.

## Tests

- Red before the change: 7 failed, 15 passed (`test_postgresql_checkpoint_schema.py`,
  `test_postgresql_session.py`). The opener test was also run alone against the unchanged opener: 1 failed.
- One run after the change, `-m "not network"`, of `tests/unit/runtime/long_running`,
  `relational_store`, `document_store`, the two platform-reuse files (collaborative and autonomous work), the
  decision checkpoint persistence file and `test_npsc5e_r2_h2_q1_frozen_regression_closure.py`: 467 passed,
  1 failed, 12 skipped, 5 deselected. The failure was the new opener test building its codec registry wrongly.
- After that test fix, the two files above: 22 passed.

## Not proved

- No PostgreSQL server was contacted: the catalog queries, the privilege behaviour and the concurrent
  creation are checked only against fake connections. The physical rerun is a later step.
