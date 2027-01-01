# ECS-S5-42-FIXS record

Item: repair batch of the small EC-owned findings left open after the FIXQ, RabbitMQ reconnect and PostgreSQL
connection reuse work.
Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`.

Written by the implementer of the repairs. It is not an independent verification and sets no qualification
status and no `PASS`.

## Findings

| Finding | Result |
|---|---|
| RMQ-WORKER-LOOP | Closed. |
| RMQ-WORKER-COVERAGE | Closed. |
| FIXQ-REFUSAL-RETENTION | Closed for stores with expiry; see the limit below. |
| FIXQ-COVERAGE-BINDING | Closed for the Local Workspace injected constructor and the Nexus Celery composition with sweep tenants. |
| FIXQ-COVERED-NONHOST | Open, not changed. |
| PGC-CALLER-STATEMENTS | Partly closed. |

### RMQ-WORKER-LOOP

`RabbitMQWorker.start()` logs a transient poll error and polls again after 1 s, doubling to at most 30 s,
reset by a successful poll. The number of attempts is not bounded. The sleep is a constructor argument.
Transient: `ConnectionError`, `TimeoutError`, pika connection errors (also as the cause of the consumer's
"connection could not be opened"), a closed channel. Not transient, so the loop ends as before:
authentication, access, protocol version, AMQP reply codes 402, 403, 406, 502-506, 530, 540, any other
error, and every error of processing a message. The consumer itself does not wait between attempts: it makes one
reopening attempt per poll, so the pauses do not multiply.

### RMQ-WORKER-COVERAGE

The coverage moved to `intergrax/queueing/providers/tenant_coverage.py` (`TenantCoverage`);
`KafkaTenantCoverage` is the same class under its old name. `open_rabbitmq_worker` and
`create_rabbitmq_worker` take an optional `tenant_coverage`. A record of an uncovered tenant gets no status,
result or event under that tenant; it is logged and kept under the host tenant. The consumer acknowledges on
receipt (`auto_ack`), so the message does not return. With a coverage, a message that cannot be decoded or
names no usable tenant and task is logged and dropped, as in the Kafka worker. A failed write of the refusal
entry raises and ends the loop; the message is then already gone and only the log names it.

### FIXQ-REFUSAL-RETENTION

`TenantCoverage.refusal_ttl_seconds`, default 30 days, `None` for no lifetime, passed to the key-value
store's `ttl_seconds`. The Redis store applies it. The SQLite store ignores `ttl_seconds`, so entries kept
there stay. No sweep was added.

### FIXQ-COVERAGE-BINDING

- Local Workspace: the factory now always passes `tenant_coverage` to the worker constructor, the default one and
  an injected one. A constructor that cannot take it raises `TypeError` at start, in every mode. A constructor
  that takes `**kwargs` can still drop it. The sweep check was already on the registry the constructor receives.
- Nexus Celery composition: `artifact_sweep_tenant_ids`, which already feeds the schedule, is now also
  passed to the registry, and the registered sweep refuses other tenants.
- The qualification constructor in `scripts/proof/dg001b_r5_qualification_contracts.py` takes the parameter.

Not bound: a Nexus composition without sweep tenant ids (no list to check against); the Kafka transport bundle
(`build_kafka_transport`, no tenant list there); the sweep handler returned in `WorkerArtifactServices` for a
host that runs it directly; `intergrax/runtime/execution` is frozen and unchanged.

### FIXQ-COVERED-NONHOST

Refusing a record of a covered non-host tenant would remove the `FAILED` `host_tenant_mismatch` row that the
existing test `test_job_of_a_covered_foreign_tenant_fails_and_runs_nothing` requires. This batch may not
remove an assertion, and the curated row says the finding waits for an Operator decision. The contract change
itself would be small (the coverage names the task names run for non-host tenants, here the retention sweep).
The settling of that tenant's own pending task stays possible.

### PGC-CALLER-STATEMENTS

- Connections opened by `PostgreSQLConnectionProvider` get `keepalives_idle=30`, `keepalives_interval=10`,
  `keepalives_count=3`, each only when the DSN does not set it. A DSN or `PGSERVICE` that names a service gets
  none. libpq has no environment variables for keepalives.
- `statement_timeout_seconds` (`INTERGRAX_POSTGRESQL_STATEMENT_TIMEOUT_SECONDS`), off by default, is sent as a
  startup option after the DSN's or `PGOPTIONS` options. It is the session default, so `DISCARD ALL` keeps it.

Still unbounded:

- Without the timeout option, a live server that is slow or waits on a lock.
- With it, a network that stalls while sent data is unacknowledged (keepalives do not act then; the operating
  system's retransmission limit applies), a server process that does not react to the cancel, and a commit that
  waits for a synchronous replica.
- On Windows libpq ignores `keepalives_count` (the system uses 10), so a dead idle peer is noticed after about
  130 s instead of 60 s. Unix sockets have no keepalives.
- An injected `connection_factory` gets neither setting.

## Compatibility and operation

- `RabbitMQWorker` no longer ends on a broker outage; a supervisor that restarted it on exit now sees a running
  process that logs warnings.
- An injected Local Workspace constructor without `tenant_coverage` no longer starts, in any mode. The recording
  constructor of `test_lkw_background_worker_constructor_seam.py` gained the parameter; its assertions are unchanged.
- New connection arguments on every PostgreSQL connection of the provider. Two existing unit tests asserted the
  exact `psycopg.connect` arguments and now name the three keepalives.
- A pooler that refuses the `options` startup parameter refuses the connection when the timeout is set.
- `options` named only in a service file is replaced when the timeout is set.

## Observed, not changed

`RabbitMQMessageConsumer.poll` uses `basic_get` and ignores the timeout, so the worker loop spins on an empty
queue.

## Checks

Run on the worktree of this commit (parent `e01f4aed2f`), no xdist. This environment has no `pika` and no
`confluent_kafka`. `test_rabbitmq_reconnect.py` and the pika error cases skip without pika; they were run with
the pika package of another local worktree environment, copied read-only to `.tmp/session/fixs/`.

`igx_bounded` task names; revision is `e01f4aed2f` plus the changes of this commit:

| Run | Scope | Result |
|---|---|---|
| fixs-1red | new tests against the unchanged product code | 40 failed, 10 passed |
| fixs-3green | `tests/unit/queueing`, message bus and relational store providers, PostgreSQL connection reuse (document store, autonomous and collaborative work), `-m "not network"` | 831 passed |
| fixs-5deps | 81 files of the dependents: worker, retention and queue wiring tests, all LKW host tests, `-m "not network"` | 721 passed, 16 failed |
| fixs-6rerun | the failed worker files and their neighbours, after the correction | all passed (97 passed) |

13 of the 16 failures came from a first form of the constructor check, which read the signature; it was replaced
before fixs-6rerun. The other 3 (`test_run_and_interaction_intake_share_task_executor`,
`test_local_workspace_backend_run`, `test_host_resolved_ask_scope_reaches_retrieval`) fail because the local Ollama
has no `nomic-embed-text` model. The diff touches no memory or embedding code. They were not run on the base
revision.

No broker or database was started, so the RabbitMQ loop, the keepalives and the statement timeout were checked
with test doubles only.

The commit gate lints whole files, so the older `ruff` findings of `postgresql/config.py` and `test_postgresql.py`
were fixed mechanically (type annotation form, imports, layout). `fixs-7pg` ran the relational store provider tests
again after that: 163 passed.
