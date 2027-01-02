# II-W7-07 - DEC-07 decision dossier and decision record: distributed qualification environment

| Field | Value |
| --- | --- |
| Task | IIS-W7-07 (legacy II-W7-07; DEC-07, U-08, X-20) |
| Consumers | IIS-W8-01, IIS-W8-02, IIS-W8-03; also IIS-W8-04 |
| Base SHA of every code claim | `e500a5d7f1a6f85705870447be5212d3e7f2faf5` |
| State | Candidate prepared in phase A. Nothing was executed, started or probed. No PASS. |
| **DECISION (Operator)** | **B, single host counts** - freeze change: none; date: 2027-01-02. The Operator chose the recommended option in chat ("all recommended options") after DEC-07 was listed as open |
| Qualified environment | multi-process, single Windows host, native PostgreSQL 17 (throwaway cluster, loopback), no broker |
| Topology for IIS-W8-01 | a single-host multi-process topology satisfies "actual distributed execution topology"; the forbidden claims of section 3, column B, apply |
| Not decided here | acceptance of IIS-W7-07 or of any W8 task; no infrastructure outside option B |

The specification makes IIS-W1-07 infrastructure needs an input (soft dependency). No IIS-W1-07 record exists at
the base SHA, so the needs below are derived from the W8 task texts and must be re-checked against that record.

Environment freeze (`agent-env/rules/intergrax-core.md`, Environment): original Windows environment; no Docker,
new vendors or production configuration.

## 0. One-answer summary for the Operator

One reply decides both questions: **"DEC-07: B, single host counts"** (recommended), or another letter.

| Option | What is used | What it costs | What it leaves unproven |
| --- | --- | --- | --- |
| A | several processes on this computer, SQLite files | a W8 runner; the queue store is test support, so a product store must be promoted or the proof is weaker | the durable store the product would use; server concurrency |
| **B (recommended)** | several processes on this computer, the native PostgreSQL 17 already installed here, a throwaway cluster on the loopback address | a W8 runner and a cluster setup and teardown script; no freeze change, no new vendor | broker delivery, more than one host, network partition, database failover |
| C | containers, and/or a second computer | everything in B, a **freeze amendment** (Docker or a second machine), broker path, vendor qualification duties | one container host: still more than one host; always: production scale and live providers |

**Second question, answered by the same reply.** IIS-W8-01 asks for an "actual distributed execution topology" and
rejects process-local parallelism as proof. Recommended reading: several independent operating-system processes that
claim from one shared durable queue are not process-local, so B can close IIS-W8-01 with the declared topology
"multi-process, single Windows host, native PostgreSQL, no broker". If the Operator requires more than one host, B
closes IIS-W8-02 and IIS-W8-03 only, and IIS-W8-01 needs C with two hosts.

**Consequence of B.** No statement about multi-node operation, a broker, network partition or production capacity may
be made from W8 (section 3, forbidden claims). A later consumer that needs one of them needs its own qualification.

**If nothing is decided.** IIS-W7-07 stays open, GATE-II-ADAPTIVE cannot be opened, and no W8 or W9 task can be accepted.

The decision is recorded in the table at the top. The sections below are the material it was taken on.

### What phase A changed since the base SHA (branch `ii-integration`)

Sections 1 to 5 describe the base SHA. Two of their statements are overtaken on the integration branch; both changes are
implemented, not qualified, and cover processes that share one SQLite file on one host:

- Aggregate accounting (P2 row 3): an owner now refreshes from the shared store and appends only while the scope is
  unchanged; a store without that conditional append admits nothing. Locally tested with several owner instances over
  one store, not with separate processes.
- Run budget (P2 row 1): `SharedDurableExecutionBudgetLedger`, selected by `INTERGRAX_RUN_BUDGET_LEDGER_DB`, re-reads
  and retries after a lost compare-and-swap; locally tested with four spawned processes (`w8/II-W8-02_DISTRIBUTED_BUDGET.md`).

Still process-local: execution capacity admission and its queue (`w8/II-W8-01_CAPACITY.md` section 5), and the worst
case of a model call in flight. Under B the budget stays in a SQLite file beside the PostgreSQL queue store.

## 1. Properties W8 must qualify, and what exists

"Wired" means a composition call was found by search. "Behaviour" is unproven for this candidate in every row.

### P1 - Parallelism beyond one process (IIS-W8-01)

| Mechanism (path, symbol) | Wired | Limit |
| --- | --- | --- |
| `intergrax/queueing/providers/document_store/document_store_task_queue.py:320` `DocumentStoreTaskQueue` (row claim by compare-and-set; `claim_pending` :785, `claim_task_for_wake` :935) | yes | Needs a `ConditionalDocumentStore` that survives restart |
| `.../document_store/colocated_worker.py` `DocumentStoreTaskWorker` (broker-free polling) | yes: `applications/local_workspace_application/workspaces/sync_runtime.py:205,240`; `intergrax/runtime/vendor_knowledge/sync_runtime.py:373` | Those are sync workers, not an Intelligence goal path |
| `intergrax/applications/_shared/queue_worker_wiring.py:116` `wire_optional_queue_execution` (Celery worker, document-store row is authoritative) | yes: `applications/legal_application/host/factory.py:236`; `applications/dispute_sim_application/host/factory.py:163` | Needs a non-memory broker (`production_queue_resolver.py`, `require_celery_broker_url_for_strict`). Direct `rabbitmq`/`kafka` backends are refused (`BROKER_WIRING_NOT_BUILT`, :168) |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py:258` `BoundedMultiAgentFanOutService` (max 64 concurrent, 256 items) | consumed by `coordination_intent_executor.py:233`; no construction of that executor found in `intergrax/` or `applications/` | In-process. W1 inventory: "Parallelism is process-local; distributed proof absent" (`w1/II-W1-01_INVENTORY.md:452`) |
| Capacity admission, `intergrax/applications/_shared/production_capacity_wiring.py` `resolve_production_capacity_wiring` | without a cluster: `UNQUALIFIED_NO_CLUSTER`, mutations refused | W1 inventory :786: only process-local admission located. No shared admission or backpressure across workers found |

### P2 - Shared budget (IIS-W8-02)

| Mechanism | Wired | Limit |
| --- | --- | --- |
| `intergrax/runtime/execution/budget/persistence.py:426` `DurableExecutionBudgetLedger`, `:547` `DurableRunBudgetLedgerFactory`, over KV or document store CAS | yes: queue worker (`runtime/task/worker_bootstrap.py:120`, `runtime/execution/worker_host_task_execution_composition.py:86`) | Per Run. A concurrent writer gets `StaleRunBudgetSnapshotWriteError` and reloads; a newer attempt fences the old one. No merge or retry: aggregate behaviour of several workers under contention is unknown |
| `intergrax/distributed/providers/sqlite_kv_store.py:14` `SqliteDistributedKVStore` (`compare_and_set` :96) | provider exists | Single host |
| `runtime/execution/budget/aggregate_accounting.py` `ExecutionAggregateAccounting` + `sqlite_accounting_store.py` `SqliteAccountingEventLog` | yes: ADAS `search_controller.py:478` | **Not safe across processes by code reading**: state is replayed only at construction (:464), admission uses a `threading.Lock` and in-memory books, the table has no uniqueness constraint. Two processes can both admit against the same limit |
| `intergrax/autonomous_work/postgresql_worker_accounting_repository.py:49` `PostgreSQLWorkerAccountingRepository` | host wiring not assessed | AW worker envelope, not the canonical Run budget |

Provider quota shared across workers: no mechanism identified (unknown).

### P3 - Recovery after process loss (IIS-W8-03)

| Mechanism | Wired | Limit |
| --- | --- | --- |
| Row lease and fence: `.../document_store/task_row_lease.py`; `renew_row_claim` (queue :1090); `lease_heartbeat.py` | in both worker paths above | Lease expiry by wall clock; one host shares one clock |
| `recover_interrupted_running` (queue :1366, called at `colocated_worker.py:157`), `recover_interrupted_wake` (:1432), `runtime/task/worker_bootstrap.py:352` `schedule_pending_wake_republish` | yes | - |
| `runtime/tools/sqlite_idempotency_store.py:35` `SQLiteIdempotencyStore` (`claim` :210, `BEGIN IMMEDIATE`) | yes (Celery wiring requires a durable ledger) | No PostgreSQL implementation found: the ledger stays host-local |
| `runtime/enterprise_reliability/sqlite_provider_invocation_store.py:114` `SQLiteProviderInvocationStore` (uncertain effects) | used by strict hosts; not traced here | Host-local |
| `runtime/long_running/postgresql_task_checkpoint_store.py:73`; `runtime/execution/postgresql_decision_checkpoint_persistence.py` | openers in `runtime/persistence/postgresql_opens.py`; the host factories inspected open the default (debug) checkpoint store | PostgreSQL resume path is not the default host wiring |

### P4 - Tenant isolation (IIS-W8-04)

| Mechanism | Limit |
| --- | --- |
| Tenant-partitioned task rows and delivery/row tenant check (`document_store_task_queue.py:96`, `:216`) | Shared pending/running index partitions; no per-tenant fairness found |
| Tenant column or key in `SqliteDistributedKVStore`, budget persistence, accounting log, checkpoint stores | Application-level filtering; database-level isolation not assessed |
| `tests/unit/runtime/tools/test_nt10_idempotency_store_tenant_isolation.py` | Not run; single process |

### Durable document stores

| Store | Status |
| --- | --- |
| `intergrax/integrations/providers/document_store/postgresql/adapter.py:30` (`put_if_absent`, `replace_if_match` :69, restart-durable) | product provider; existing vendor |
| MongoDB provider (`.../document_store/mongodb/`) | exists; no local non-Docker server is recorded |
| `testing_support/cross_process_spine/durable_document_store.py:43` `SqliteFileDocumentStore` | **test support, not a product provider**; `put_if_absent`/`replace_if_match` use `BEGIN IMMEDIATE` (:191, :218), but `delete_if_match` (:257) and `execute_partition_atomic_batch` (:270) rewrite the whole table under a per-process lock only |

## 2. What can and cannot be qualified inside the freeze

Inside = one Windows host, several OS processes, no Docker, no new vendor. Precedent: native PostgreSQL 17.6 on
this Windows host, throwaway local cluster (`ECS-S5-34/DIST_SCALE_X_NATIVE_POSTGRESQL_PHYSICAL_RUN_RECORD.md` under
`qualification/enterprise_campaign/`). Its current availability was not probed. A native Redis or RabbitMQ: unknown.

| Property | Can | Cannot |
| --- | --- | --- |
| P1 | Real claim/fence contention between worker processes; bounded queue, overload and starvation on one host | Network partition, multi-host scaling, scaling curve beyond one machine's CPU/RAM; broker behaviour without a native broker |
| P2 | Limit conservation per Run across processes with cancel and kill | Aggregate accounting across processes without a product change (P2 row 3); real provider quotas (no live calls); cross-host contention |
| P3 | Hard kill of a worker, lease expiry, reclaim, duplicate delivery, stale settle rejected, resume from durable checkpoint, no duplicate effect against a local fake effect sink | Host loss, disk loss, clock skew, database failover, real external effect uncertainty |
| P4 | Cross-tenant negative matrix through workers; bounded noisy neighbour on one host | Isolation across network or deployment boundaries; capacity isolation at cluster scale |

## 3. Options

No calendar estimate is given; costs are stated as work and environment.

| | A - local processes, SQLite files only | B - local processes over native PostgreSQL | C - freeze amendment: containerized or multi-host |
| --- | --- | --- | --- |
| Environment | Windows; no server | Windows; native PostgreSQL, throwaway cluster, loopback | Docker `postgresql:16.6` + `rabbitmq:3.13-management` (DIST-SCALE-X locked profile), and/or a second host |
| Freeze change | none | none, if the Operator confirms native PostgreSQL counts as inside | **required** |
| Work | Multi-process W8 runner; queue rows on a test-support store (or promote it, a product change) | Multi-process W8 runner composing `DocumentStoreTaskWorker` over the PostgreSQL store; cluster setup/teardown script; SQLite idempotency ledger remains | B plus restore of the container stack, broker path, and for multi-host a second machine and network configuration |
| Common to all | At the base SHA, product work for cross-process aggregate accounting and shared admission is needed before P2/P1 can pass. The accounting part is implemented on the integration branch; cross-process capacity admission and queue bounds (owner: Capacity) are still open |||
| Limits | Single writer per SQLite file; throughput numbers reflect file locks, not the product | One host, one database instance, no broker | Without a second host still one physical machine; vendor qualification duties apply |
| Leaves unproven | A product durable task store; server concurrency; broker; multi-host | Broker delivery and loss; multi-host; partition; failover; PostgreSQL idempotency; locked DIST-SCALE-X profile | Single container host: multi-host, partition. Both: production scale and live providers |

### Claims forbidden under each option

| Claim | A | B | C one host | C two hosts |
| --- | --- | --- | --- | --- |
| "Distributed" or "multi-node" without the words "multi-process, single host" | forbidden | forbidden | forbidden | allowed for the tested topology only |
| Qualified on a production database backend | forbidden | PostgreSQL, tested version only | PostgreSQL, tested version only | same |
| Broker delivery, broker outage or redelivery | forbidden | forbidden | RabbitMQ only if exercised | same |
| Network partition, host loss, failover tolerance | forbidden | forbidden | forbidden | only injected and observed faults |
| Horizontal scaling envelope or capacity figure for production | forbidden | forbidden | forbidden | forbidden beyond the measured topology |
| DIST-SCALE-X locked-profile evidence | forbidden | forbidden | allowed only with the exact locked versions | same |
| Process-local fan-out as distributed proof (IIS-W8-01 negative oracle) | forbidden | forbidden | forbidden | forbidden |
| Production admission or live provider behaviour | forbidden | forbidden | forbidden | forbidden |

### Recommendation: B

It exercises the product's own durable store provider and claim/fence path with real process loss, needs no freeze
change and no new vendor, and has a local precedent. State the qualified environment in the DEC-07 record as
"multi-process, single Windows host, native PostgreSQL, no broker". A is weaker because its queue store is test
support. Choose C only if a W8 or consumer claim must cover a broker or more than one host.

Open for the Operator besides the option: whether IIS-W8-01 "actual distributed execution topology" is satisfied by
a single-host multi-process topology. If not, B cannot close IIS-W8-01 and C with two hosts is needed.

## 4. Reusable qualification scripts and infrastructure (not started)

| Asset (under the repository root) | Needs | Reuse for W8 |
| --- | --- | --- |
| `tests/qualification/dist_scale_x/` P4 crash and restart (`p4_physical_crash.py`, `p4_physical_restart.py`, `p4_crash_worker.py`), `_worker_dsn.py` (DSN via environment), manifest schema (`evidence_manifest.py`, `evidence_schema.py`) | PostgreSQL | P3; evidence format for all |
| Same directory, WL-2/WL-3/WL-5 (`wl_02_hot_tenant_p3.py`, `wl_03_hot_key_contention.py`, `wl_05_persistence_heavy.py`) | PostgreSQL | P4 noisy neighbour, contention |
| Same directory, P2/P3 multiprocess workers, WL-6, WL-7 soak (`wl_07_soak_mixed_load.py`) | PostgreSQL + RabbitMQ (`_p2_support.py:43` `LOCK_ENV_DEFINITION` is Docker) | Option C; harness ideas only for B |
| `tests/qualification/pdc_x/d4/` (`_worker_process.py`, `_lock_holder_process.py`, crash/restart tests) | local processes | P3 process-kill pattern |
| `tests/unit/queueing/test_arch_freeze_076_b_out_of_process_queue.py`, `_arch_freeze_b_queue_worker.py` | SQLite | P1/P3 two-worker claim and stale settle |
| `tests/unit/queueing/test_afs_w3_23_p9_queue_crash_recovery.py`, `test_afs_w7_10_idempotency_claim.py` | local | P3 negative fixtures (crash injection, not a process kill for p9) |
| `testing_support/cross_process_spine/` (`harness.py`, `hitl_worker_cli.py`, `durable_document_store.py`) | SQLite; Kafka for the Kafka CLI | Cross-process runner skeleton |
| `infra/integration/docker-compose.yml`, `infra/docker/*`, host `docker/` compose files | Docker | Option C only; forbidden before a decision |

Historical DIST-SCALE-X records are prior evidence with scoped limits
(`qualification/DIST_SCALE_X_PARENT_QUALIFICATION_EVIDENCE.md`); none is evidence for an Intelligence candidate.

## 5. To confirm in phase B

- IIS-W1-07 infrastructure needs and locked load profiles (LOAD, STRESS, SPIKE, SOAK, RECOVERY, MIXED-TENANT).
- That a native PostgreSQL cluster starts (an installation folder of version 17 exists on this host; nothing was started), and whether any native broker exists, after the decision, not before.
- That the Intelligence execution path of the candidate actually goes through the queue and durable-budget wiring above.
- The P2 reading (cross-process over-admission) by a two-process negative test.
