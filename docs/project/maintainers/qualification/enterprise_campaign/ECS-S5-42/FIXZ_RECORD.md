# ECS-S5-42-FIXZ: repairs of findings W-1 to W-5 and X-1 of the FIXW and FIXX delta review

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`.
Input: `INDEPENDENT_DELTA_FIXW_FIXX.md`. Base: `586dc37565`, branch `ecs-s5-42-fixz`. An AI session record; not an
external audit and not a qualification.

## Findings, repairs, behaviour change for installers

| Finding | Repair | Behaviour change for installers |
|---|---|---|
| W-1 | The check of `public` asks `pg_catalog` for the existing tables and for schema and table privilege; it no longer looks names up with `to_regclass` there. One warning names each existing table that cannot be read. | A role without `USAGE` on `public` or `SELECT` on a table there now opens the store and gets a warning; readable leftover rows still refuse. |
| W-2 | `TenantCoverage` rejects blank or padded `host_tenant_id` and `tenant_ids`. Docstring wrap fixed. | A composition that passes such an id now fails at construction with `ValueError`. |
| W-3 | Test only: the reopen of the real consumer raises `socket.gaierror` and `start()` polls again. | None. |
| W-4 | Permanent broker errors are decided first; `__context__` is followed only when `__suppress_context__` is false. | A refused login or access raised over a name resolution failure now ends the worker instead of being retried. |
| W-5 | A due report cut off at its limit with no foreign row logs that the check was incomplete. | One new start warning for a tenant-bound scheduler with at least 1000 due rows and none foreign among them. |
| X-1 | `GOVERNANCE_AUDIT_EVENT_SOURCE_VERSION = "1.0.0"`, the first version of this protocol. | None at run time; a sink needs `events` and `dropped_event_count`. |

W-1 decision: a table that exists but cannot be read is a warning, not a refusal, as the finding proposes. Without
any of the four tables in `public` nothing is logged. W-2 construction sites: the only product construction is
`worker_tenant_coverage` of the LKW host, whose ids are stripped by `resolve_local_workspace_host_tenant_binding`
and by the retention composition; the other sites pass a coverage through. W-6 was not in scope.

## Red and green

Red: the new and adjusted tests on the unchanged product code, five files:
`.venv/Scripts/python.exe -m pytest -q` on `tests/unit/runtime/long_running/test_postgresql_checkpoint_schema.py`,
`tests/unit/queueing/test_kafka_worker_tenant_coverage.py`, `tests/unit/queueing/rabbitmq/test_rabbitmq_worker.py`,
`tests/unit/runtime/long_running/test_scheduler_host_tenant.py`,
`tests/unit/contracts/test_ecs_s5_42_fixx_contract_versions.py`: 33 failed, 70 passed. Failures: 17 in the PostgreSQL
file (15 of them older tests, red only because their fake database now answers the catalog query), 10 for W-2,
4 for W-4, 1 for W-5, 1 for X-1. The two W-3 cases passed on the unchanged code: W-3 is a missing test, not a defect,
so no red run exists for it.

Green, same command, first run after the repair: 2 failed, 101 passed (the new W-1 warning used a logger name that
the module does not define). After that fix the PostgreSQL file: 19 passed.

Dependents, the 47 unit and application test files that name a touched module (list from `git grep`):
`python scripts/hooks/igx_bounded.py run --name fixz-dep --limit 1800 -- <worktree>/.venv/Scripts/python.exe -m pytest -q <47 files>`
First run: 2 failed, 584 passed, 10 skipped in 921.58 s. Both failures were
`test_postgresql_checkpoint_store_refuses_unguarded_insert` in
`tests/unit/runtime/architecture/test_npsc5e_r2_h2_q1_frozen_regression_closure.py`: its fake cursor had no `fetchall`,
which the real `PostgreSQLExecutionResult` has. The method was added to the fake; no assertion changed. Rerun of that
file alone: 31 passed in 622.35 s.

Static: `ruff check` and `ruff format --check` on the touched files pass. `pyright` on the touched files reports
errors only on lines this change did not edit (6 in product files, 12 in test files; none in the NPSC5e file); not repaired here.

The `.venv` of this worktree lacked pika; `uv sync --locked --inexact --extra dev` installed the locked versions.

## Unproven

- PostgreSQL permission behaviour is unproven live: no server was used; the tests use a fake database. This covers
  the catalog query itself, its `ANY(%s)` parameter and the two privilege functions without `USAGE`.
- No RabbitMQ broker was used. The resolver case of W-3 runs pika's own connection code with `socket.getaddrinfo`
  replaced; the broker side is a fake.
- W-5 still reports nothing about foreign rows that become due after the start.
