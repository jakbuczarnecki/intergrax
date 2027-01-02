# Enterprise Campaign - migration and rollback texts

DRAFT for publication. Installer-facing. Nothing here records a test run, a PASS, an approval or a recertification.

Sources: `INDEPENDENT_AUDIT_A.md` section 6 (ids `A-6.x`), `INDEPENDENT_AUDIT_B.md` M1-M7 (ids `B-Mx`), `INDEPENDENT_AUDIT_C.md` section 7 (ids `C-Mx`). Statements were checked by reading the code at `d008cb682d` against `G2` `4d605cc0ce`; no step below was executed.

Behaviour delivered by `ECS-S5-42-FIXW` and `ECS-S5-42-FIXX` is not in `d008cb682d`; its sentences were checked against the merged code at `738919d2be`. Behaviour delivered by `ECS-S5-42-FIXY`, `FIXZ`, `FIXAA` and `FIXAB` was added from their records and read in the code at `2a3876fc03`. Behaviour delivered by `ECS-S5-42-FIXAC` (C-M15 to C-M19 and the A-6.11 additions) was added from its record and the independent delta review of it (`INDEPENDENT_DELTA_FIXAC.md`, read at `77b64f08dc`). The texts must be checked again at the final candidate.

"Old" means the `G2` behaviour. "New" means the Enterprise Campaign candidate.

## 1. Order of groups

Groups name the reopen records (`ARCHITECTURE_REOPEN_DRAFT_<group>.md`).

| Rule | Reason |
|---|---|
| `LKW_HOST` is not published before `MESSAGING`. `MESSAGING` is not reverted while `LKW_HOST` stays. | The LKW host imports the tenant topic names, the tenant coverage and the Kafka bundle from `MESSAGING`. |
| `TOOL_AUTHORIZATION` is reverted before `IDENTITY` or together with it. | Tool authorization reads the run identity that `IDENTITY` carries. |

A rollback of a whole group means: restore the group's files to their `G2` versions with a new commit. It also restores the weaker checks of `G2`. Groups share callers, so the remaining tree must be built and checked after any partial rollback.

## 2. Messaging, persistence and long-running work

### A-6.1 Broker transport builders (`MESSAGING`)

- **Old:** `build_rabbitmq_transport` and `build_kafka_transport` took no tenant coverage.
- **New:** both require the `tenant_coverage` argument. `None` serves every tenant. `create_rabbitmq_worker` and `create_kafka_worker` keep `None` as the default, so a worker built through them serves every tenant unless a coverage is passed.
- **New:** a coverage that does not include its host tenant is rejected.
- **Action before the upgrade:** change every caller. Pass a coverage that includes the host tenant; pass `None` only for a deliberately shared worker. Give all workers on one RabbitMQ queue the same coverage.
- **Rollback:** remove the argument. A task that a worker refused is not replayed; enqueue it again.

### A-6.2 RabbitMQ delivery (`MESSAGING`)

- **Old:** a broker failure ended the worker, and redelivery of a failed message had no limit.
- **New:** delivery is at least once. The worker polls again after connection errors. After 20 redeliveries the task is recorded `FAILED` with an uncertain outcome. The redelivery count is kept for 30 days.
- **New:** DNS resolution failures are retried like other connection errors. A refused login or access ends the worker, also when it is raised while a name resolution failure is handled.
- **Action before the upgrade:** give tasks with external effects an idempotency key, keep handlers shorter than the broker heartbeat, and replace any alarm that relied on the worker process exiting. Review `FAILED` tasks after a store outage of several minutes. The redelivery count belongs to the message body, so identical messages share it.
- **Rollback:** stop the workers, then revert. The count keys can stay; they expire.

### A-6.3 Kafka topic and consumer group names (`LKW_HOST` with `MESSAGING`)

The upgrade and rollback steps are B-M1 and B-M2. Correction to the audit A text: the suffixed names are derived by the LKW host wiring only. A Kafka integration that does not call `tenant_kafka_name` keeps its configured names.

### A-6.4 Delayed tasks in the document-store queue (`MESSAGING`)

Correction to the audit A text: `G2` already kept delayed tasks in their own index, shared by all tenants.

- **Old:** one delayed index for all tenants.
- **New:** one delayed index per tenant and one for all tenants. A claim moves rows of the old shared index into the new ones, one page at a time. `G2` does not read the new indexes.
- **Action before the upgrade:** do not run `G2` and new workers on one queue. A delayed row written by a `G2` process is picked up only when a new worker claims.
- **Rollback:** stop delayed enqueues and let the delayed rows become due and run before reverting. Rows left in the new indexes are not run until the new code runs again.

### A-6.5 Tenant id at enqueue (`MESSAGING`)

- **Old:** an empty or padded tenant id was accepted.
- **New:** the document-store queue refuses it. Kafka and RabbitMQ enqueue refuse it too, with a `ValueError` raised at `enqueue`, before any status write or publish.
- **New:** `TenantCoverage` is stricter. A blank or padded `host_tenant_id` or entry of `tenant_ids` is refused with `ValueError` at construction, and `tenant_ids` must contain the host tenant.
- **Messages already published:** the Kafka worker commits a message with a padded or blank tenant as unusable; its status stays `PENDING` (finding W-6). Nothing runs it later.
- **Action before the upgrade:** strip tenant ids in callers. Drain, or enqueue again under the stripped id, every pending task with a padded id.
- **Rollback:** none needed.

### A-6.6 Artifact retention sweep (`MESSAGING`, `LONG_RUNNING`)

- **Old:** the sweep ran for any tenant named in a task.
- **New:** a production-mode worker registry with an artifact store refuses to start without `artifact_sweep_tenant_ids`, and the sweep runs only for those tenants. Without production mode the setting is optional.
- **New:** a padded tenant id in the setting is refused.
- **New:** worker composition must name the sweep tenants explicitly. `worker_bootstrap.compose_worker_artifact_services` takes `sweep_tenant_ids` with no default, and `build_nexus_task_execution_registry` and `create_nexus_celery_worker_app` with an `artifact_store` refuse a missing argument also in lab mode. `None` is an explicit choice of every tenant.
- **New:** `agent_runtime_context.compose_worker_artifact_services` is unchanged and still gives an unrestricted sweep handler to a host that imports it.
- **Action before the upgrade:** affected are hosts and own code that compose a worker. List every tenant whose artifacts must expire, without surrounding spaces, and pass it, or pass `None` on purpose.
- **Rollback:** remove the setting and the new argument; the sweep is unrestricted again.

### A-6.7 PostgreSQL schema (`LONG_RUNNING`)

- **Old:** when the configured schema did not exist, the tables were created in `public`.
- **New:** the schema is created and used. Rows left in `public` are not read. This concerns task checkpoints, terminal records, scheduled resumes, the scheduler ledger and decision checkpoints.
- **New:** opening the task checkpoint store refuses to start while rows remain in `public` in any of `task_checkpoints`, `task_execution_terminal`, `scheduled_resumes` or `scheduler_ledger`, unless this is explicitly acknowledged with `acknowledge_unread_public_rows=True` in the composition code; there is no environment setting.
- **New:** `open_postgresql_decision_checkpoint_store` refuses to open while `public.decision_checkpoints` has rows and another schema is configured, unless it gets `acknowledge_unread_public_rows=True`. Code that constructs `PostgreSQLDecisionCheckpointPersistence` directly is not checked. Affected are installations with such rows and every composition that opens this store.
- **New:** an existing `public` table that the role cannot read does not stop the start; one warning names each such table. This was not run against a live PostgreSQL.
- **Action before the upgrade:** stop all workers and look for these tables in `public`. Create the schema and move each table with `ALTER TABLE public.<table> SET SCHEMA <schema>`. If several tenants shared `public`, copy rows by tenant instead. Move the terminal records too, otherwise finished tasks can run again.
- **Rollback:** reverting the code is not enough. If the tables were moved into the schema, `G2` finds them there and no step is needed. If they were not moved, stop all workers, merge the new rows into the `public` tables, rename or drop the tables in the schema, and only then start `G2`.

### A-6.8 PostgreSQL index and connections (`PERSISTENCE_PROVIDERS`)

Correction to the audit A text: only the PostgreSQL document store keeps idle connections; the checkpoint stores open one connection per use.

- **Old:** no `COLLATE "C"` index on the document table; one connection per operation.
- **New:** a document table created by the new code gets the index; an existing table does not. The document store keeps up to 4 idle connections for 60 seconds.
- **Action before the upgrade:** in each tenant schema run `CREATE INDEX CONCURRENTLY intergrax_document_records_row_key_c ON intergrax_document_records (partition_key, row_key COLLATE "C")`. Allow 4 more connections per document store and process in `max_connections` or the pooler limit.
- **Rollback:** the index can stay. Idle connections close when the process stops.

### A-6.9 DynamoDB stored format and expiry (`PERSISTENCE_PROVIDERS`)

- **Old:** floats in the `G2` form, no `expires_at` attribute; `ttl_seconds` had no effect on reads.
- **New:** integral floats are stored tagged, items carry `expires_at` and conditional writes a `write_id`. The new code reads both forms. Expired items are no longer returned, by the client clock. `Decimal` input and numbers outside the DynamoDB range are refused, and the key `intergrax:float` is reserved.
- **Action before the upgrade:** keep host clocks synchronized. Upgrade all readers of a table together. Check for records that were written with a time-to-live and are still expected to be readable after it.
- **Rollback:** `G2` reads a tagged float as a map and ignores `expires_at`, so expired items become visible again. Before reverting, rewrite items with tagged floats and delete expired items.

### A-6.10 Scheduler tenant binding (`LONG_RUNNING`)

- **Old:** one scheduler served the rows of all tenants.
- **New:** a scheduler bound to a host tenant serves that tenant only, and refuses a resume request or recurrence rule of another one. A bound host needs a store whose `list_paused` and `claim_due` accept `tenant_id`; `cancel` accepts an optional `tenant_id`.
- **New:** a bound scheduler logs once at start the count of due rows that belong to other tenants, looking at the first 1000 due rows; a host that only calls `tick` gets no such report.
- **New:** when that report is cut off at 1000 due rows and none of them is foreign, a warning says that the check was incomplete.
- **Action before the upgrade:** run one bound host for each tenant found in the schedule store. Update third-party stores used by a bound host; an unbound host does not need the filter.
- **Rollback:** revert the code. Rows left `PENDING` become visible again and overdue ones fire at once.

### A-6.11 Kafka run ids (`MESSAGING`)

- **Old:** every enqueue wrote `PENDING` again, also for a settled task, and a run id could be used for another task.
- **New:** a run id names one submission (task name and payload). Another task name or payload under a used run id raises `ValueError("kafka_task_queue_run_id_reused")`.
- **New:** a repeat of a settled task, also of a `FAILED` or cancelled one, returns its handle; nothing is written or published. The `PENDING` status is written by compare-and-set, so a repeat no longer resets a status the worker settled.
- **New:** a repeat that loses that write to a worker that is just starting still publishes the message and writes no status. A repeat that loses it to a settled task returns the handle and publishes nothing; it emits `ENQUEUE_REQUESTED` without `ENQUEUED`, so a monitor must not read that pair as a lost enqueue.
- **Known limit:** when two first enqueues of one run id overlap, the task index can say `PENDING` while the status says `SUCCEEDED`; `purge_completed` then does not remove the task.
- **Action before the upgrade:** affected are all callers of the Kafka task queue. To run a settled task again, use a new run id or purge it with `purge_completed`. Check callers that reuse a run id with a changed payload, such as a changed priority of a manual ingest. A manual ingest without `change_token` is not published again after it settled, also when the file content changed.
- **Rollback:** `G2` ignores the submission records; a repeat then sets a settled task back to `PENDING` and publishes it again. Stop the producers that repeat run ids before reverting. Tasks settled before the upgrade have no record and any repeat returns them unchanged.

### A-6.12 Order of tied rows and prefix queries (`PERSISTENCE_PROVIDERS`)

- **Old:** tied rows of a sorted query had no defined order and a next page could skip the rest of a tie. MongoDB paging could skip rows after a null or missing sort value. A Cassandra prefix query left out keys whose next character is U+FFFF or above.
- **New:** tied rows come in ascending `row_key` order, also under a descending sort. MongoDB pages rows with null or missing values. Cassandra returns the keys that were left out. The MongoDB server sort has one more key; index use and sort cost were not measured, and no live server was used.
- **New:** MongoDB paging is still not complete when one sort path holds different non-null types.
- **Action before the upgrade:** affected are callers that page sorted queries and callers of Cassandra prefix queries. Finish paged walks, or plan to restart them from the first page: a cursor issued before the upgrade inside a tie can repeat or miss rows. Check consumers of prefix results for the additional keys.
- **Rollback:** restart walks started on the new code. The old skips and the old prefix bound return. No stored data changes.

## 3. Local Knowledge Workspace host

### B-M1 Kafka topic and group: upgrade (`LKW_HOST`)

- **Old:** all hosts use `INTERGRAX_KAFKA_TOPIC` and `INTERGRAX_KAFKA_CONSUMER_GROUP` as written (`intergrax.tasks` and `lkw-background-ingest` in compose).
- **New:** both names get the suffix `.<label>-<digest>` derived from the host tenant. The events, status and results topics keep their names.
- **Action:**
  1. Stop the file watcher and the HTTP host so that nothing new is published. Leave the `G2` worker running.
  2. Run `kafka-consumer-groups.sh --bootstrap-server <broker> --describe --group <old group>` and wait until `LAG` is 0 on every partition of the task topic. If several tenants share the broker, drain and stop all of them, because in `G2` they share one topic and group.
  3. Stop the `G2` worker. Back up the watcher checkpoint and the queue key-value store.
  4. Check the tenant settings of B-M3.
  5. Keep the base topic and group settings unchanged and identical for host, worker and watcher. Do not add the suffix by hand.
  6. Create the topic with `python -m local_workspace_application.host.kafka_topic_setup`, with the host settings and bootstrap servers. It prints the topic name. Compose does this itself (`lkw-kafka-tenant-topic`).
  7. Upgrade all three processes together: start the worker, then the host, then the watcher.
  8. Submit one job, confirm it finishes and that the new group has lag 0.
  9. Keep the old topic until the rollback period has ended.
- **Rollback:** B-M2.

### B-M2 Kafka topic and group: rollback (`LKW_HOST`)

- **Old:** not applicable; this is the way back from B-M1.
- **New:** `G2` does not read the suffixed topic. Jobs left there do not run and stay `PENDING`.
- **Action:** stop the watcher and the HTTP host and leave the new worker running until the lag of the suffixed group is 0.
- **Rollback steps:**
  1. Stop the worker and deploy `G2` for all three processes together, with the same base settings.
  2. If the new worker could not drain the topic, list the jobs still `PENDING` and submit them again on `G2`. For watcher jobs, restore the checkpoint from B-M1 step 3 or change the files so that they are detected again. This path has not been tested.
  3. Check the committed offsets of the old group before starting `G2`. If they expired, the group may read the old topic from the start.
  4. Delete the suffixed topic only after every job is settled.

### B-M3 Start-up refusals (`LKW_HOST`)

- **Old:** a host started with recovery, Slack or watcher settings that name another tenant, and recovery touched that tenant's rows.
- **New:** host, worker and watcher refuse to start with `local_workspace_host_recovery_tenant_mismatch: <setting>`.
- **Action before the upgrade:** set each of these to the host tenant or leave it empty, and run one host for each further tenant:
  - `LOCAL_WORKSPACE_TENANT_CONNECTION_BOOTSTRAP_TENANT_IDS`
  - `LOCAL_WORKSPACE_SLACK_TENANT_ID`, even when Slack is disabled
  - `LOCAL_WORKSPACE_FILE_WATCHER_TENANT_ID`, when the watcher is enabled
- **Rollback:** restore the old values. `G2` then acts for the other tenants again.

### B-M4 Host principal (`LKW_HOST`)

- **Old:** host-owned jobs ran as a `USER` principal.
- **New:** they run as a `SERVICE` principal with the same tenant and account name, and cannot act as a human approver.
- **Action before the upgrade:** update policies, reports and audit filters that select these jobs by principal type `USER`.
- **Rollback:** new records are `USER` again; records already written keep `SERVICE`.

### B-M5 `BackgroundWorkerConstructor` (`LKW_HOST`)

- **Old:** called without `tenant_coverage`.
- **New:** `tenant_coverage` is always passed, and an injected constructor must name the parameter. One without it, also one that only takes `**kwargs`, is refused with `TypeError` before it is called.
- **Action before the upgrade:** add the keyword parameter and pass it on to the Kafka worker. Do not accept and ignore it.
- **Rollback:** a constructor whose parameter defaults to `None` works with both versions.
- **Deprecation rule:** this is an immediate break of a constructor protocol. The governance policy asks for a deprecation entry or a stated reason. The reason proposed by audit B is that a compatible fallback would run a worker without a tenant limit. Accepting that reason is not decided here.

### B-M6 HTTP-host message bus (`LKW_HOST`)

- **Old:** with the bus enabled, the HTTP host's Kafka bus had no key-value store and could not publish.
- **New:** it publishes to the tenant's topic, so an enabled message-bus tool can start real background jobs of its own tenant.
- **Action before the upgrade:** review `LOCAL_WORKSPACE_ENABLE_MESSAGE_BUS` and the enabled tool ids; leave the bus off if this is not wanted.
- **Rollback:** the host stops publishing. Drain the topic first (B-M2).

### B-M7 Sync worker binding (`LKW_HOST`)

- **Old:** ingestion recovery and the sync worker could process rows of other tenants in a shared document store.
- **New:** only rows of the host tenant are processed; rows of other tenants stay `PENDING`.
- **Action before the upgrade:** list the tenants with open rows and run a host for each of them.
- **Rollback:** `G2` processes the rows of all tenants again.

A job that a worker refuses because its tenant is not covered stays `PENDING`. The LKW README stated `FAILED` in one place (audit B F3); the README now carries the corrected sentence.

## 4. Identity, tools, governance, hosts

### C-M1 Run binding (`IDENTITY`)

- **Old:** `bind_run` was called without an identity.
- **New:** it is always called with `canonical_identity`, which may be `None`. Conflicting tenants or users raise an error.
- **New:** a version constant marks the `bind_run` contract.
- **Action before the upgrade:** add the keyword to every own implementation and carry the identity to the tool call. The identity is runtime-only: set it again after deserializing a run request.
- **Rollback:** group rollback (after `TOOL_AUTHORIZATION`). An implementation with the optional keyword also works with the old code.

### C-M2 Record storage (`TOOL_AUTHORIZATION`)

Correction to the audit C text: `G2` already used the tenant prefix when the context had a tenant.

- **Old:** record tools used the caller's partition key, confined to the context tenant only when there was one.
- **New:** the key is always `intergrax.records.tenant.v1:<tenant>:<key>` with the run's tenant. A call without a run tenant is refused.
- **Action before the upgrade:** records stored without the prefix are not reachable through the tools, and no migration is delivered. Export them, decide the owning tenant of each and write them again under that tenant.
- **Rollback:** the old code reads records under the prefix only through a context with the same tenant; a context without a tenant cannot address them. Export records written after the upgrade first.

### C-M3 Secrets, feature flags and memory (`TOOL_AUTHORIZATION`)

- **Old:** secret paths, flag users and memory users came from the call.
- **New:** secrets must lie under `tenants/<tenant>/`; empty, `.` and `..` segments and backslashes are refused. Flag and memory users must equal the trusted run identity.
- **Action before the upgrade:** move secrets to the tenant path and make sure runs that use these tools carry an authenticated identity.
- **Rollback:** keep the secrets at the old paths as well until the upgrade is accepted.

### C-M4 Human decisions (`TOOL_AUTHORIZATION`)

- **Old:** the approver did not have to be the verified human of the run.
- **New:** the approver comes from the trusted identity, must be a `USER` principal of the same tenant, and a differing `user_id` in the call is refused. The text `[recorded-by:` is reserved in notes.
- **Action before the upgrade:** route approvals through a human login. Legal API callers are service principals and cannot approve with this tool. Remove the reserved text from own notes.
- **Rollback:** group rollback. Review decisions recorded after it, because the approver is no longer checked.

### C-M5 Cost quotas (`TOOL_AUTHORIZATION`)

Correction to the audit C text: `G2` already denied a request with no matching quota.

- **Old:** the cost tools accepted a `scope_id` naming another tenant, and quotas were matched by resource type and `scope_id` only.
- **New:** a `scope_id` that does not name the run tenant or a `<scope>:<id>` form is refused. Quotas are first filtered by `scope_kind`; a quota without `scope_kind` counts as a tenant quota, so a limit for an `agent:`, `user:` or other scope without it no longer matches and the request is denied. A tenant id that reads as a scope is refused.
- **New:** `QuotaGovernanceReport` and `TenantFairnessQuotaPlan` carry `schema_version` `2.0.0`.
- **Action before the upgrade:** set `scope_kind` on every limit that is not a tenant limit and check that each active tenant has a matching quota.
- **Rollback:** group rollback. The `G2` quota model ignores the extra `scope_kind` field, so stored data can stay; consumers that require schema `1.0.0` must be checked.

### C-M6 Tool outcomes and idempotency (`TOOL_EFFECT`)

- **Old:** some failures before submit were stored as completed, and some codes and certainty values differed.
- **New:** an error proven to occur before submit releases the key, so the same key can run again. A deliberate refusal keeps its claim. A failure with a possible effect is stored as uncertain and refused.
- **New:** a call cancelled or past its deadline before submit releases its key too, so a retry with the same key runs instead of replaying `task_cancelled`. This replaces the sentence of audit C M6 that cancel and deadline before submit still complete the key.
- **Action before the upgrade:** check consumers that match outcome code or certainty. Resolve uncertain entries through recovery, not by retry.
- **Rollback:** drain running tool calls and resolve uncertain entries first, then group rollback.

### C-M7 Resources without a tenant (`GOVERNANCE_BOUNDARY`)

- **Old:** a tenant request could reach a resource that named no tenant.
- **New:** it is denied unless the resource sets `resource_is_global=True`. A global resource that also names a tenant is denied.
- **New:** a version constant marks the middleware subject contract.
- **Action before the upgrade:** set `resource_tenant_id` in every own hook producer. Declare a resource global only if it is shared on purpose.
- **Rollback:** group rollback. Remove the new field from own code, because the old contract does not have it.

### C-M8 Blocking hooks and execution start (`GOVERNANCE_BOUNDARY`)

- **Old:** a blocking result of a context-build hook did not stop the node. In strict or production posture execution could be built without a context engine or model adapter.
- **New:** a block gives a failed node. Construction and run are refused when either part is missing. Lab posture keeps the skip.
- **Action before the upgrade:** review own context hooks that return a block, and configure both parts.
- **Rollback:** group rollback; blocks are advisory again.

### C-M9 Governance audit trail (`GOVERNANCE_BOUNDARY`)

- **Old:** the in-memory audit sink grew without limit.
- **New:** it keeps the newest 10,000 events, warns once and counts the dropped ones. Shipped hosts use this sink, so their trail is also lost at a restart.
- **New:** the event source protocol carries `GOVERNANCE_AUDIT_EVENT_SOURCE_VERSION = "1.0.0"`; a sink needs `events` and `dropped_event_count`.
- **New:** the governance audit read raises `GovernanceAuditReadIntegrityError` for every read once the sink has dropped an event, and the declarative tool wiring accepts an optional audit sink.
- **Action before the upgrade:** a host that needs a complete trail must wire a durable sink; no shipped host does. Watch for the warning and export before the limit.
- **Rollback:** group rollback; memory growth returns.

### C-M10 Legal identity (`LEGAL_HOST`)

- **Old:** identity in the request body could differ from the authenticated caller.
- **New:** a difference gives 400, and an authenticated credential without a tenant gives 403. A fail-closed posture accepts identity from the authenticated context only, whatever `LEGAL_IDENTITY_SOURCE` says.
- **Action before the upgrade:** give every credential a tenant. Remove tenant and user from request bodies or make them equal to the credential.
- **Rollback:** group rollback. Clients that send matching values work with both versions.

### C-M11 Legal model provider (`LEGAL_HOST`)

- **Old:** without `LEGAL_LLM_PROVIDER` the host used Ollama.
- **New:** there is no default. `LEGAL_LLM_PROVIDER` wins, then `INTERGRAX_LLM_*`. Without a selection, or with an unknown name, the host refuses to start.
- **Action before the upgrade:** set `LEGAL_LLM_PROVIDER=ollama` to keep the old behaviour, and check whether `INTERGRAX_LLM_*` is set, because it now takes effect.
- **Rollback:** the explicit setting can stay.

The build document of the legal application lists the extras to install; it is corrected. Follow the corrected list when building images.

### C-M12 Skill bundles (`SKILL_REGISTRY`)

- **Old:** a bundle could remove or replace skills of others, and a failing bundle left partial changes.
- **New:** removal, replacement and additions outside the manifest are refused, and the registry is restored on error.
- **Action before the upgrade:** list every skill a bundle registers. Use a new skill identifier instead of replacing one.
- **Rollback:** group rollback.

### C-M13 Debug endpoints (`LONG_RUNNING`)

Correction to the audit C text: the three checkpoint errors are not `ValueError`, so the `G2` router did not turn them into a 409; they surfaced as server errors.

- **Old:** an invalid, non-resumable or stale checkpoint gave a server error (500).
- **New:** 409 with the detail `checkpoint_restore_validation_failed`, `checkpoint_not_resumable` or `checkpoint_write_conflict`. Task progress responses have the new fields `task_snapshot_valid` and `task_snapshot_error`. The progress response model has no version field.
- **Action before the upgrade:** treat 409 as a state conflict, accept the new fields and do not parse message texts.
- **Rollback:** group rollback.

### C-M14 DG-001 proof scripts (`TOOLING`)

- **Old:** `--env-json` was accepted, and an environment file was written to disk.
- **New:** the option and the file are gone. Qdrant is a prerequisite.
- **Action before the upgrade:** pass settings through the environment and start Qdrant. Delete old environment files, because they may hold credentials.
- **Rollback:** group rollback.

### C-M15 Product dashboard reads (`GOVERNANCE_BOUNDARY`, assigned after the inventory)

- **Old:** `/ops/dashboard/unified` and `/ops/dashboard/governance` answered a caller without a tenant.
- **New:** both need a verified tenant. A service key without a tenant gets 403 and a call without identity gets 401, also on a host that wires no harness identity. `/ops/dashboard/health` stays open.
- **New:** a verified tenant that is not the host tenant gets 403 `host_tenant_mismatch`. A host that binds no tenant (for example a non-strict Governed Contractor host) compares nothing, so any verified tenant still reads its totals.
- **Action before the upgrade:** affected are dashboards, monitors and scripts that read these two paths. Give them a credential with the host tenant.
- **Rollback:** the two paths answer callers without a tenant, and callers of another tenant, again.

### C-M16 File watcher after a settled failure (`LKW_HOST`)

- **Old:** a batch whose task had already failed was reported as enqueued and dropped.
- **New:** the watcher reports `enqueue_failed` with `background_ingest_task_settled_failed` and keeps the batch pending. The warning repeats on every poll cycle until a file of the batch changes, also after a restart. A task that was published and failed before the watcher read its status is reported the same way.
- **Action before the upgrade:** monitors must accept the new reason and the repeated warning; replace or touch a file that fails permanently.
- **Rollback:** the old silent drop returns.

### C-M17 Refused side effect without a rule or port (`TOOL_EFFECT`)

- **Old:** the call was refused and raised, and the trace had no authorization event.
- **New:** the trace also has `meaningful_side_effect_authorization_required`.
- **Action before the upgrade:** update trace consumers that count events per call.
- **Rollback:** the event is gone again.

### C-M18 Context build blocked by the after-hook (`GOVERNANCE_BOUNDARY`)

- **Old:** the initialized shared context stayed in the task metadata.
- **New:** the task metadata is not changed.
- **Action before the upgrade:** none for hosts that do not read the shared context of a blocked build.
- **Rollback:** the empty shared context is left again.

### C-M19 Host tenant is required (`HARDENING`, to be classified again)

- **Old:** a host with a blank host tenant let every task pass the tenant gate.
- **New:** a fail-closed host, in the product and strict profiles, without a named tenant refuses every task with `host_tenant_required`. Laboratory and development hosts are unchanged.
- **New:** a newly generated product host reads the setting `<PREFIX>_HOST_TENANT_ID`, and `HarnessApplication` takes an optional `tenant_id`.
- **Action before the upgrade:** name the host tenant. A host factory that was generated earlier has no such setting: edit its code by hand to pass the tenant. The `.env.example` files of `dispute_sim` and `legal` describe the tenant as needed only for STRICT; the product profile needs it too.
- **Known limit:** a freshly generated product host and a strict `HarnessApplication` cannot be composed at all, also before this change.
- **Rollback:** a blank host tenant passes every task again.

`PACKAGING` needs no migration text; images must be rebuilt to contain the new extras and system libraries.

## 5. Open points

- The repairs of findings W-1 to W-5 and X-1 were tested with fakes only: no live PostgreSQL permission setup and no real broker.
- Audit A lists limits that stay after the upgrade: one RabbitMQ redelivery count for identical messages, delayed rows in a mixed fleet, and a DynamoDB rollback that exposes expired items. They are stated in A-6.2, A-6.4 and A-6.9.
- The watcher resubmission path of B-M2 has not been tested.
- The behaviour of C-M16 to C-M19 was tested with fakes and unit tests only, and the delta review read code and ran no test.
- The behaviour of A-6.11, A-6.12, C-M15 and the decision store check of A-6.7 was tested with fakes and unit tests only: no live Kafka, Cassandra, MongoDB, DynamoDB or PostgreSQL.
