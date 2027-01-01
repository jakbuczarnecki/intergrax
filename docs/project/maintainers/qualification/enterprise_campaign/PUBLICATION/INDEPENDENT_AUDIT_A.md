# Audit record: ECS-X-AUD-A, product code of MESSAGING, PERSISTENCE_PROVIDERS and LONG_RUNNING

- Item: ECS-X-AUD-A (ENTERPRISE CAMPAIGN)
- Candidate: `7456984b56f86afcfc74800a66bc2dbf627dfc68`
- Baseline: G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`
- Reviewer: AI session, not an external audit
- Method: reading only. I ran no test, linter, broker or database. This record is not a G6 pass and not a review-record PASS.
- Path root: every path below is relative to `D:\Projekty\_wt\intergrax\ec-integration\`. Line numbers are those of the candidate.

## 1. Verdict per group

| Group | Verdict | Condition |
|---|---|---|
| MESSAGING | ACCEPTED WITH FINDINGS | Fix A-1 before publication. Correct the reopen draft (section 5). |
| PERSISTENCE_PROVIDERS | ACCEPTED WITH FINDINGS | No code defect found in the provider files. Correct the class of two parts and add migration text. |
| LONG_RUNNING | ACCEPTED WITH FINDINGS | Resolve A-2 and A-3, at least in the warning and the migration and rollback text, before publication. |

## 2. Findings

| ID | Severity | Group | Location | Defect |
|---|---|---|---|---|
| A-1 | MEDIUM | MESSAGING | `intergrax/queueing/providers/kafka/kafka_task_queue.py:97-139`, `intergrax/queueing/providers/rabbitmq/rabbitmq_task_queue.py:61-98`, `kafka_worker.py:177-181`, `rabbitmq_worker.py:209-216` | The brokers accept a task with a padded tenant id, and the worker then discards it. |
| A-2 | MEDIUM | LONG_RUNNING | `intergrax/runtime/long_running/postgresql_task_checkpoint_store.py:106-130, 218-249` | Terminal, schedule and ledger rows left in `public` become unread, and the warning checks only `task_checkpoints`. |
| A-3 | MEDIUM | LONG_RUNNING, PERSISTENCE_PROVIDERS | `PUBLICATION/ARCHITECTURE_REOPEN_DRAFT_LONG_RUNNING.md` (rollback), `postgresql_task_checkpoint_store.py:106-130`, `intergrax/runtime/persistence/postgresql_opens.py:41-43` | Reverting the code does not make the `public` rows readable again. The draft says only to revert. |
| A-4 | LOW (not confirmed) | MESSAGING | `rabbitmq_worker.py:47-70, 162-164` | A DNS failure during a broker outage probably ends the worker. |
| A-5 | LOW | MESSAGING | `intergrax/queueing/providers/tenant_coverage.py:22, 33-41` | A coverage that omits its own host tenant refuses the host's tasks, against its docstring. |
| A-6 | LOW | MESSAGING | `rabbitmq_worker.py:218-220, 274-289` | Workers with different coverages on one RabbitMQ queue remove each other's tasks. |
| A-7 | LOW | MESSAGING | `intergrax/runtime/task/worker_bootstrap.py:94-123, 228-232` | Sweep tenant ids are not stripped or rejected when padded. |
| A-8 | LOW | LONG_RUNNING | `intergrax/runtime/long_running/scheduler.py:105-109, 217-258` | After a host is bound to a tenant, other tenants' schedule rows stay PENDING with no signal. |

No HIGH finding. I found no SQL injection and no tenant boundary weaker than in G2. The product diff hunks under `intergrax/` add no import from `agents` or `applications`.

## 3. Details

### A-1 MEDIUM: padded tenant id on Kafka and RabbitMQ

**Cause.** Neither broker `enqueue`, nor their shared base class, validates the tenant. They write a PENDING status and publish. The worker's transport reference rejects the same id (`kafka_delivery.py:109-111` returns None for a padded tenant). The document-store queue refuses such an id at enqueue (`document_store_task_queue.py:547-553`).

**Scenario.** A caller enqueues with tenant `"acme "` and receives a handle.
- **Kafka:** the worker commits the message as unusable. The task never runs and its status stays PENDING. The log gives the position but not the task. G2 ran this task.
- **RabbitMQ with a coverage:** the message is dropped with a log line only (`rabbitmq_worker.py:212-214`).
- **RabbitMQ without a coverage:** the message is marked settled before processing. If the KV or ledger store fails at that moment, the message is acknowledged. No FAILED row is written, because `_records_failure` (128-132) returns False. The task is lost silently, whereas G2 wrote FAILED.

**Compared with the records.** FIXQ (V4/F6) states only that the worker refuses such a message. This is worse than stated, because enqueue reports success first.

**Smallest fix.**
1. Refuse an empty or padded tenant in both broker `enqueue` methods, before the status write.
2. On RabbitMQ, settle before processing only when the payload names no task at all.

### A-2 MEDIUM: unread `public` rows other than checkpoints

**Cause.** The store now creates and uses the configured schema. The check at 124-130 looks only at `public.task_checkpoints`. The early return at 116-121 skips it once the new table exists, so the warning appears on the first start only. `task_execution_terminal` (218-227), `scheduled_resumes` and `scheduler_ledger` move to the new schema in the same way.

**Scenario.** A G2 installation configured a schema that did not exist, so its rows are in `public`. After the upgrade:
- A cancelled or finished task has a terminal record in `public`, and `get_terminal_record` returns None.
- A late redelivery or resume request passes the terminal check and the task runs again.
- If `public.task_checkpoints` is absent or empty, there is no warning at all.
- Due scheduled resumes stop firing.

**Reach.** The terminal persistence reads through the configured checkpoint store (`intergrax/runtime/execution/execution_terminal/persistence.py:283`). A search of Python files under `intergrax`, `applications` and `agents` found no caller of `open_postgresql_task_checkpoint_store`, only its definition. The exposure is therefore operator or third-party composition, which is why this is not HIGH.

**Compared with the records.** PG_CHECKPOINT_SCHEMA states that `public` rows are no longer read. It does not state the lost terminal protection or the one-time warning.

**Smallest fix.** Check all four tables on every start, and name each table that has rows. Refusing to start until the operator has moved or acknowledged the rows is safer, because a missing terminal record fails open.

### A-3 MEDIUM: rollback does not restore `public` data

**Scenario.** The candidate has started once, so the configured schema and its tables exist. The operator reverts to G2. G2 uses `search_path TO <schema>, public`, which now resolves to the new tables. The old `public` rows stay unread, and the operator believes the rollback succeeded.

**Smallest fix.** Add the rollback steps of section 6.7 to the draft. No code change is needed.

### A-4 LOW, not confirmed: DNS failure ends the RabbitMQ worker

**Cause.** `_is_transient_poll_error` accepts connection errors and pika's `AMQPConnectionError`. `socket.gaierror` is an `OSError` but not a `ConnectionError`, so it would not match. I could not find the pika source to confirm that pika raises the raw `gaierror`. That part is from memory.

**Scenario.** A broker container restarts and its host name does not resolve for some seconds. The worker raises at 163-164 and its process ends. FIXS claims the worker survives a broker outage. G2 also ended here, so this is a gap in the new guarantee and not a regression.

**Smallest fix.** Treat `socket.gaierror` as transient, and add a unit test that raises it from the connection factory.

### A-5 LOW: coverage without its host tenant

**Scenario.** A third-party host builds `TenantCoverage(host_tenant_id="a", tenant_ids={"b"})`. Tasks of `a` are refused and acknowledged, although the docstring says they run. `__post_init__` checks only the TTL. The one product constructor I found always includes the host (`artifact_retention.py:151-156`).

**Smallest fix.** Reject this combination in `__post_init__`.

### A-6 LOW: shared RabbitMQ queue

**Scenario.** Worker 1 covers tenant `a`, worker 2 covers tenant `b`, and both read one queue. Worker 1 receives a task of `b`, records a refusal and acknowledges it. Worker 2 never sees the task, and its status stays PENDING. Kafka derives topics per tenant; RabbitMQ takes the queue name only from configuration.

**Reach.** Tier-3 queue wiring refuses RabbitMQ (`intergrax/applications/_shared/queue_worker_wiring.py:166-171`).

**Smallest fix.** State in the builder docstring and migration text that all workers on one queue need the same coverage.

### A-7 LOW: padded sweep tenant ids

**Scenario.** A host passes `artifact_sweep_tenant_ids=["acme "]`. The identity carries `acme`, so the sweep refuses its own tenant and retention stops. This fails closed. The local workspace host strips its list. I did not check whether the Celery schedule does.

**Smallest fix.** Reject padded ids where the set is built (line 230).

### A-8 LOW: other tenants' rows in a shared schedule store

**Scenario.** One G2 host served schedules of tenants `a` and `b`. After the upgrade it is bound to `a`. The rows of `b` are never claimed, and nothing reports them. The tenant check in `cancel` also works only when the caller passes `tenant_id`. A pattern search found no product caller that invokes `cancel` on a scheduler or store.

**Smallest fix.** Log the count of due rows outside the bound tenant once at start, and add the migration text of section 6.10.

### Limits already in the records that are worse than stated

- **RabbitMQ redelivery limit (FIXT).** The record says 20 redeliveries last about 8 minutes. Several workers on one queue share the count, so the limit is reached sooner. A store outage longer than that window marks healthy tasks FAILED with an uncertain outcome.
- **Delayed rows after rollback (FIXM H2).** The same problem exists in a mixed fleet: G2 workers do not see delayed rows written by the candidate. The MESSAGING draft mentions neither case.
- **DynamoDB rollback (FIXM H1/I5).** G2 ignores `expires_at`. Rows that have expired but are not yet deleted become visible again after a rollback.

## 4. Areas read with no defect found

- **RabbitMQ:** settlement uses only the delivering channel. The producer retries only before publish. An unsettled message returns on close.
- **Kafka:** the commit follows settlement or a recorded refusal.
- **Delayed index:** a crash between its two writes is recoverable.
- **PostgreSQL session:** connections are reset and `search_path` is set again before reuse. Fork, close during borrow, pool size and age are handled.
- **PostgreSQL document client:** SQL values are parameterized and schema names are validated and quoted. Prefix range, NUL handling and keyset paging are correct.
- **Schedule stores:** parameter order and tenant filter are correct in `claim_due`, `list_paused` and `list_uncertain`.
- **DynamoDB:** conditional writes, both stored forms and paging past expired rows are correct.

Not charged to this change: `broker_worker_base.py:259-260` returns without a status write when a terminal record already exists. The task status can then stay PENDING or RUNNING. The diff does not change that code.

## 5. Class and reopen judgement

| Part | Proposed | Judgement |
|---|---|---|
| MESSAGING | C | Right. |
| LONG_RUNNING | C | Right. |
| PERSISTENCE_PROVIDERS, provider files in general | B | Right. |
| `intergrax/runtime/persistence/postgresql_opens.py` | B | Wrong. It changes where durable decision checkpoints live. Move it to LONG_RUNNING or class it C. |
| DynamoDB stored format (tagged floats, `expires_at`, `write_id`) | B | Doubtful. It is a persisted format that G2 misreads. Under the fail-safe rule it is C. If it stays B, record the reason and include the text of section 6.9. |

**MESSAGING reopen draft** (lists INV-3, INV-4, INV-7, REL-2, REL-3, REL-4, REL-7)
- Add INV-5: new `SettlingMessageConsumer` contract and a new mandatory builder argument.
- Add INV-8: the worker now decides by tenant coverage.
- Assess REL-6: an unusable ledger entry or an exhausted redelivery limit ends as FAILED.
- Correct "workers require a tenant coverage". Only `build_rabbitmq_transport` and `build_kafka_transport` require the argument, and they accept None. `create_rabbitmq_worker` and `create_kafka_worker` default to None, which serves every tenant.
- Extend the rollback section with delayed rows, Kafka topic and group names, and leftover redelivery count keys.

**LONG_RUNNING reopen draft** (lists INV-5, INV-7, INV-8, REL-3, REL-4)
- Assess REL-6 and INV-3, because terminal records can become unread (A-2).
- Correct "third-party stores must be updated". This holds only for a host bound to a tenant (`require_tenant_filter`).
- Replace the rollback section (A-3).

**Both drafts** are bound to inventory revision `c410fc49e2`, not to this candidate, and must be rebound. This audit read the files that their "Open" points list as not independently checked. It did not test them.

## 6. Required migration texts

### 6.1 Broker transport builders (deprecation announcement required)
- **Old:** `build_rabbitmq_transport` and `build_kafka_transport` took no coverage.
- **New:** `tenant_coverage` is mandatory. None means that every tenant is served.
- **Operator action:** pass a coverage that includes the host tenant. Use None only for a deliberately shared worker. Give all workers on one RabbitMQ queue the same coverage.
- **Rollback:** remove the argument. Refused tasks are not replayed; enqueue them again.

### 6.2 RabbitMQ delivery
- **Old:** a worker ended on a broker failure, and a failed delivery was not redelivered under a limit.
- **New:** delivery is at least once. The worker reconnects after connection errors. After 20 redeliveries the task is FAILED with an uncertain outcome.
- **Operator action:** give tasks with external effects an idempotency key. Keep handlers shorter than the heartbeat. Review FAILED tasks after any store outage of several minutes. Do not use process exit as the broker alarm.
- **Rollback:** stop the workers, then revert. Count keys expire after 30 days and can be left.

### 6.3 Kafka topic and group names
- **Old:** G2 topic and consumer group names.
- **New:** changed names. Messages in the old topics are not read.
- **Operator action:** stop producers, drain the old topics with G2 workers, then upgrade.
- **Rollback:** drain the new topics with the candidate first, then revert.

### 6.4 Delayed tasks in the document-store queue
- **Old:** one index for ready and delayed tasks.
- **New:** delayed tasks have a separate index that G2 does not read.
- **Operator action:** do not run G2 and candidate workers on one queue.
- **Rollback:** stop delayed enqueues and let the delayed rows become due and run before reverting. Otherwise they wait until the candidate runs again.

### 6.5 Tenant id at enqueue
- **Old:** a padded tenant id was accepted.
- **New:** the document-store queue refuses an empty or padded id. Kafka and RabbitMQ must do the same once A-1 is fixed.
- **Operator action:** strip tenant ids in callers, and drain or enqueue again any pending task with a padded id before the upgrade.
- **Rollback:** none needed.

### 6.6 Artifact sweep
- **Old:** the sweep ran for any tenant.
- **New:** a production worker refuses to start without `artifact_sweep_tenant_ids` and sweeps only those tenants. Lab mode is unrestricted.
- **Operator action:** list every tenant whose artifacts must expire, without surrounding spaces.
- **Rollback:** remove the setting. The sweep is then unrestricted again.

### 6.7 PostgreSQL schema
- **Old:** if the configured schema did not exist, tables were created in `public`.
- **New:** the schema is created and used. Rows in `public` are not read. This covers task checkpoints, scheduled resumes, the scheduler ledger, terminal records and decision checkpoints.
- **Operator action:** before the first start, stop all workers and look for these tables in `public`. Create the schema and move each table with `ALTER TABLE public.<table> SET SCHEMA <schema>`. If several tenants shared `public`, copy rows by tenant instead. Move the terminal records as well, otherwise finished tasks can run again. Do not rely on the warning, which covers only `task_checkpoints` and only the first start.
- **Rollback:** reverting the code is not enough. If the tables were moved, G2 finds them in the schema and no step is needed. If they were not moved, stop all workers, merge the new rows into the `public` tables, rename or drop the tables in the schema, and then start G2.

### 6.8 PostgreSQL index and connections
- **Old:** no `COLLATE "C"` index, and one connection per operation.
- **New:** new tables get the index, existing tables do not. Each store keeps up to 4 idle connections for 60 seconds.
- **Operator action:** in each tenant schema run `CREATE INDEX CONCURRENTLY intergrax_document_records_row_key_c ON intergrax_document_records (partition_key, row_key COLLATE "C")`. Raise `max_connections` or the pooler limit by 4 per store and process.
- **Rollback:** the index can stay. Connections close when the process stops.

### 6.9 DynamoDB format
- **Old:** G2 float form and no expiry attribute.
- **New:** tagged floats, `expires_at` and `write_id`. The candidate reads both forms. Expiry uses the client clock.
- **Operator action:** keep host clocks synchronized. Upgrade all readers of a table together.
- **Rollback:** G2 reads tagged floats as maps and ignores `expires_at`. Before reverting, rewrite items with tagged floats and delete expired items.

### 6.10 Scheduler tenant binding and store signatures (deprecation announcement required)
- **Old:** one scheduler served the rows of all tenants.
- **New:** a bound scheduler serves one tenant, and refuses a foreign resume request or recurrence rule. A bound host needs a store that supports the tenant filter.
- **Operator action:** run one bound host per tenant found in the schedule store. Update third-party stores used by a bound host. Pass `tenant_id` to `cancel`.
- **Rollback:** revert the code. Rows left PENDING become visible again, and overdue ones fire at once.

## 7. Coverage

**Read in full**
- `.tmp/session/v5/`: `MESSAGING.diff`, `PERSISTENCE_PROVIDERS.diff`, `LONG_RUNNING.diff`
- Both reopen drafts, `INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md`, `held_path_freeze.v1.json`
- `intergrax/queueing/providers/`: `broker_worker_base.py`, `tenant_coverage.py`; Kafka worker, delivery, task queue and consumer; RabbitMQ worker, consumer, producer, channel and task queue
- `intergrax/queueing/`: `worker/execution.py`, `worker_bootstrap.py`, `bootstrap.py`
- `intergrax/runtime/background_execution/`: `reentry_admission.py`, `transport_ref.py`
- `intergrax/runtime/long_running/`: `scheduler.py`, `uncertain_reconciler.py`, `scheduled_resume.py`, `wiring.py`
- `intergrax/runtime/persistence/postgresql_opens.py`, the PostgreSQL relational `session.py` and the PostgreSQL document-store `client.py`
- `applications/local_workspace_application/host/background_worker_constructor.py`
- 14 ECS-S5-42 records: RMQ_SETTLEMENT_LIVE, RABBITMQ_RECONNECT, DSQ, FIXM to FIXU, PG_CHECKPOINT_SCHEMA, PG_CONNECTION_REUSE

**Read in part**
- `broker_task_queue_base.py` (20-194)
- `document_store_task_queue.py` (75-1585)
- `postgresql_task_checkpoint_store.py` (1-963)
- `runtime/task/worker_bootstrap.py` (60-369)
- `intergrax/applications/_shared/queue_worker_wiring.py` (125-324)
- RabbitMQ `bundle.py` (50-266) and Kafka `bundle.py` (50-234)
- `artifact_retention.py` (125-169) and `background_worker_factory.py` (95-208)
- `PUBLICATION_CLASSIFICATION.md` (1-275, 394-445)

**Seen only as diff hunks**
- SQLite `store.py`, `persistence_contract.py`, `harness_host_auxiliary_wiring.py`, lab `factory.py`, `colocated_worker.py`
- `_shared/p2/clients.py`, `_shared/p2/factories.py` (including the DynamoDB code), `document_store_query_support.py`, PostgreSQL document-store `bundle.py`, relational `config.py`
- Kafka `config.py`, `opens.py`, `tenant_routing.py`, topic and producer files, and `config.example.yaml`
- RabbitMQ `opens.py`, the `message_consumer.py` contract, `runtime/transport/bootstrap.py`, `vendor_knowledge/sync_runtime.py`

**Not read**
- All tests, so I give no opinion on test coverage of these changes
- `CROSS_CUTTING_REGISTER`, the delivery specification itself, and the `igx-autonomy` text
- pika and botocore source, so A-4 is unconfirmed
- Product files outside the three diffs, except those listed above and single search hits

DONE: ECS-X-AUD-A audited by reading only; all three groups are ACCEPTED WITH FINDINGS (0 HIGH, 3 MEDIUM, 5 LOW), with A-1 to fix and A-2 and A-3 to resolve before publication.
