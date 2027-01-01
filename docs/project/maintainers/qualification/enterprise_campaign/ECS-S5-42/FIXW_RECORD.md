# ECS-S5-42-FIXW record

Base: `d008cb682d`. Confirmed findings of `PUBLICATION/INDEPENDENT_AUDIT_A.md` (A-1, A-2, A-4 to A-8) and F3 of
`PUBLICATION/INDEPENDENT_AUDIT_B.md`. No live Kafka, RabbitMQ or PostgreSQL server, no container and no network were
used; provider behaviour is shown on in-process fakes. Nothing under `intergrax/runtime/execution`, `.github`,
`scripts` or `PUBLICATION` changed. A-3 (rollback text of the reopen draft) is not part of this package.

## Red and green

First red run, six targets (the new and changed test files and the RabbitMQ directory), before any behaviour change:
34 failed, 106 passed. One preparation was needed: the new error class `PostgreSQLUnreadPublicRowsError` was declared
first, without behaviour, because the schema test file could not be imported without it (collection error).
First green run of the same targets: 3 failed, 137 passed (one existing test that expected the old drop of a padded
tenant, and a blank or empty tenant that only ended after the redelivery limit). After the two corrections the
RabbitMQ directory: 81 passed.

`test_with_a_coverage_a_plain_consumer_records_a_padded_tenant` (2 cases) was written after the change, so it has no
observed red run.

Final run of the same six targets: 142 passed.

Dependent run (`-m "not network"`): `tests/unit/queueing`, `tests/unit/runtime/long_running`, the worker retention,
message bus, provider switch gate, serving classification, NPSC-5E frozen regression and two LKW host test files.
It stopped at its 600 s limit inside the nested suites of `test_mandatory_frozen_suite_passes`; up to there 974
passed, 10 skipped, none failed. The NPSC-5E file without those 17 nested-suite cases and the two LKW files then ran:
30 passed, 17 deselected.

## A-1 - padded tenant id on Kafka and RabbitMQ (fixed)

- `BrokerBackedTaskQueueBase._require_tenant_spelling`; both `enqueue` methods call it first, before the lifecycle
  event, the status write and the publish. `ValueError`, `<kafka|rabbitmq>_task_queue_tenant_required` or
  `..._tenant_padded`, the rule of the document-store queue.
- RabbitMQ worker: `parse_named_task` (`kafka_delivery.py`) separates "names no task" (not JSON, no task id, no tenant
  text) from a blank or padded tenant. Only the first is settled before processing. A blank tenant ends `FAILED`
  (`invalid_message: field tenant_id`). A padded tenant without a coverage runs and stores its status, as before,
  but the message stays unsettled until it is stored. With a coverage, a padded spelling of a covered tenant and task
  ends `FAILED` without running; any other is refused on record under the host tenant.
- Changed existing test: `test_with_a_coverage_an_unusable_message_is_dropped_without_a_row` used a padded tenant as
  an unusable message; it now uses a blank task id.
- Tests: `test_broker_enqueue_tenant.py` (8), `test_rabbitmq_worker_settlement.py` (5 new cases).

## A-2 - rows left in `public` (fixed)

- `PostgreSQLTaskCheckpointStore` checks `task_checkpoints`, `task_execution_terminal`, `scheduled_resumes` and
  `scheduler_ledger` of `public` on every construction when another schema is configured, before any DDL. Rows found:
  `PostgreSQLUnreadPublicRowsError` with `schema` and `tables`. `acknowledge_unread_public_rows=True` (also on
  `open_postgresql_task_checkpoint_store`) turns it into one warning. No row is moved or removed.
- Tests: `test_postgresql_checkpoint_schema.py`.

## A-4 - DNS failure (fixed; the pika behaviour itself stays unconfirmed)

- `_is_transient_poll_error` accepts `socket.gaierror`, also as cause or context of another error. Whether pika raises
  it raw was not checked against a broker.

## A-5 - coverage without its host tenant (fixed)

- `TenantCoverage.__post_init__` raises `ValueError`. The one product constructor
  (`background_worker_constructor.py:worker_tenant_coverage`) gets a tenant list that holds the host
  (`artifact_retention.py`).

## A-6 - shared RabbitMQ queue (documented)

- Docstrings of `build_rabbitmq_transport` and `RabbitMQWorker`: all workers on one queue need the same coverage.
  No behaviour change, no test.

## A-7 - blank or padded sweep tenant ids (fixed)

- `build_nexus_task_execution_registry` raises `ValueError`. An empty list still refuses every tenant.

## A-8 - due rows of other tenants (fixed)

- `LongRunningScheduler.start` of a tenant-bound scheduler logs once
  `scheduled_resume_due_outside_host_tenant: <count>`, from `list_due`; no tenant name, id or payload. A failed read
  is logged by error type and does not stop the start.

## Audit B F3 - README (fixed)

- `applications/local_workspace_application/README.md` now carries the sentence of the audit; `FIXM_RECORD.md` has a
  dated correction note. Text only.

## What an installer must know

- A caller of the Kafka or RabbitMQ queue with a blank or padded tenant id now gets `ValueError`.
- A PostgreSQL store with a non-`public` schema now refuses to start while any of the four `public` tables has rows.
  This also applies when `public` is in real use by another installation or rows were copied rather than moved: pass
  the acknowledgement in the composition code. There is no environment setting for it.
- A third-party `TenantCoverage` without the host tenant in `tenant_ids` now fails at construction.
- A worker composition with a blank or padded sweep tenant id now fails at start.

## Limits that remain

- The Kafka worker still commits a message with a padded or blank tenant as unusable (messages published before this
  change); its status stays `PENDING`. Drain or enqueue again.
- A message that names a task id but no tenant text has no status row and is dropped with a log line, as before.
- Decision checkpoints left in `public` are not checked. A `public` table the role cannot read is not checked.
- The A-8 count looks at the first 1000 due rows: a full page is reported as "at least", and foreign rows behind 1000
  due rows of the host are not seen. A host that only calls `tick` gets no report.

## Not run

- Live RabbitMQ, Kafka and PostgreSQL (the live and qualification suites that need them).
- Full suites and CI. The fast pre-push profile (no pytest) passed.
- All 17 `test_mandatory_frozen_suite_passes` cases to the end (two runs hit the time limit; the cases that finished
  passed). They run suites of the execution baseline, which this package does not change.
- Pyright on the changed product files reports errors on lines this package did not change; they were left.
