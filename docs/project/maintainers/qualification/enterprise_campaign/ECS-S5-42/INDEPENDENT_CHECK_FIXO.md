# Independent review of FIXN, FIXO and PGC (ECS-S5-42-FIXOV)

Reviewer: separate read-only AI session of the role `igx-reviewer`, not an author of the reviewed code. This is an AI session, not an external audit. The text below the line is its final answer, unchanged. The orchestrator's disposition follows at the end.

---

## ECS-S5-42-FIXOV: independent review of FIXN, FIXO and PGC

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`

Reviewed: `003c502896..e31f284a23` at `e31f284a2334b39f06652175d936817c43b02c30`, in `D:\Projekty\_wt\intergrax\ec-integration`. I only read code. **I ran no test, probe or command.** `LKW` stands for `applications/local_workspace_application`; all paths are relative to the worktree root.

## Verdict per package

| Package | Verdict | Reason |
|---|---|---|
| A. FIXN (HTTP host bus scoped to its tenant) | ACCEPTED WITH FINDINGS | Topic and tool tenant binding are correct. V6 is LOW. |
| B. FIXO (repairs of F1-F20) | ACCEPTED WITH FINDINGS | No path found that blocks, loops or hands over a foreign record. V1-V4 are LOW; the stated reason for F6 is wrong. |
| C. PGC (PostgreSQL connection reuse) | ACCEPTED WITH FINDINGS | No state leak and no replay found. V5 is LOW. |

No HIGH or MEDIUM finding.

## F1-F20, I3, I5

| Item | State | Evidence |
|---|---|---|
| F1 | CLOSED | Hand-over removed. `intergrax/queueing/providers/kafka/kafka_worker.py:189-231` has no republish path. |
| F2 | CLOSED | A foreign record settles FAILED again. Start refusal: `LKW/host/recovery_tenants.py:11-29`, called at `LKW/host/background_worker_factory.py:129-130` and `LKW/file_watcher/sidecar.py:648-659`. |
| F3 | CLOSED | Same removal as F1. |
| F4 | CLOSED | Same removal as F1. |
| F5 | CLOSED | Setup step `LKW/host/kafka_topic_setup.py:12-16`; ordered before the worker at `LKW/docker/docker-compose.kafka.yml:92-93,138-157`. See V2 and V3. |
| F6 | OPEN, low residual | The author's reason is not true for the envelope tenant (V4). |
| F7 | CLOSED | `intergrax/integrations/providers/message_bus/kafka/opens.py:84-101` and `bundle.py:129-150` open no consumer. |
| F8 | CLOSED | `intergrax/integrations/_shared/p2/clients.py:134-140,162-163`; `factories.py:131-139`. |
| F9 | OPEN, acceptable | `clients.py:364-369`: a resent delete answers False, and the docstring says so (`:346-349`). The reason is true: a deleted row carries no write id. |
| F10 | CLOSED | `clients.py:87-88,104`. |
| F11 | CLOSED | `clients.py:63,73-74`. |
| F12 | CLOSED | `clients.py:80-82`. |
| F13 | CLOSED | `clients.py:54,278-306`. The cursor comes from the last returned row (`:247-266`), so the look-ahead loses nothing. |
| F14 | PARTLY CLOSED, acceptable | `factories.py:213-216` expires only items that have `data`. The extra read and second write remain; they cost requests, not correctness. |
| F15 | CLOSED | Record corrected. |
| F16 | OPEN, acceptable | `intergrax/queueing/providers/document_store/document_store_task_queue.py:1118-1155`. The reason is true: a stale row only re-adds an index entry, and the claim checks the source row (`:1108-1112`). |
| F17 | CLOSED | Covered non-host tenant is tested. |
| F18 | PARTLY CLOSED | Most tests were added. The resent-delete test is missing, as the author states. |
| F19 | CLOSED by reading | The scripts were run neither by the author nor by me. |
| F20 | CLOSED for the two documents | One stale echo remains in a script (V8). |
| I3 | CLOSED | Through F8. |
| I5 | PARTLY CLOSED | Only the F9 residual is left. |

## New findings

**V1. LOW | `intergrax/queueing/providers/kafka/kafka_worker.py:197-198,223-231`, `intergrax/queueing/providers/broker_worker_base.py:284-291,355-362` | A foreign record can settle another tenant's pending task**
- Scenario: someone who can write to tenant A's topic publishes a record naming tenant B and the id of a task pending for B. A's worker writes FAILED under B in the shared key-value store. B's worker then finds a terminal status, acknowledges the genuine record and never runs it.
- Size: it needs broker write access and a known task id. It adds capability only where broker permissions are set per topic, because otherwise the writer could write to B's topic directly. The tools cannot reach it (point 2).
- Closes it: do not write status rows under a tenant the worker does not cover (use a host-scoped refusal record), or authenticate the envelope.

**V2. LOW | `intergrax/queueing/providers/kafka/confluent_kafka_topic.py:19-20`, `intergrax/integrations/providers/message_bus/kafka/opens.py:42-46` | The tenant topic always gets replication factor 1**
- Scenario: the README names the setup command for use outside compose. On a multi-broker cluster it creates an unreplicated topic without a warning. Losing one broker loses that tenant's queued jobs. With `min.insync.replicas=2`, publishes that need all acknowledgements fail.
- Closes it: make the value configurable, or use the broker default.

**V3. LOW | `LKW/docker/docker-compose.kafka.yml:92-93,125-135,154-157` | A slow broker start can now stop the worker from starting**
- Scenario: `lkw-kafka` has no healthcheck and both setup services are `restart: "no"`. If the last `kafka-topics.sh --create` fails because the broker is not ready, the tenant-topic step does not run. The worker, which requires its completion, does not start. The loop returns only the status of its last command, so earlier failures are hidden.
- Closes it: a broker healthcheck with `service_healthy`, or `restart: on-failure` on the setup services.

**V4. LOW | `intergrax/queueing/worker/execution.py:216,229,320`, `LKW/background_ingest/worker_handler.py:99-119` | A padded envelope tenant is accepted; the F6 reason is wrong**
- Scenario: a record with envelope tenant `" a "` and payload tenant `a`. The identity carries the stripped tenant, so the mismatch check and `require_retention` both see `a` and pass. The ingest runs for `a`, while status and result rows are stored under `" a "`, where a query for `a` does not find them.
- Size: it needs a direct broker write and resolves to the same logical tenant, so nothing crosses tenants.
- Closes it: refuse a tenant with surrounding blanks in `parse_envelope` (`kafka_delivery.py:102`), and correct the F6 row.

**V5. LOW | `intergrax/integrations/providers/relational_store/postgresql/session.py:215,245` | The rollback on return has no time limit**
- Scenario: a document store read succeeds and the server or network then goes silent. Reads do not commit (`document_store/postgresql/client.py:100-113,139-152`), so the rollback is a real round trip. The caller hangs although it has its result, and it holds the store's lock. Previously the connection was simply closed.
- Closes it: run the rollback under the same deadline as the borrow check, and close the connection when it expires.

**V6. LOW | `intergrax/queueing/providers/kafka/kafka_task_queue.py:86,94-98` | Reusing a run id resets a settled task (older defect, now reachable from the HTTP host)**
- Scenario: `task_id` is the caller's `run_id`, and enqueue always writes PENDING. An agent that enqueues again with an earlier run id overwrites the visible status of a finished task of its own tenant. `task_name` is also free, so it can enqueue any registered task, including the retention sweep.
- Size: limited to the agent's own tenant.
- Closes it: refuse an enqueue whose task id already has a status, and restrict the task names offered to tools.

**V7. INFO | `session.py:245-248,356` | Closing during a return or borrow can leave one idle connection open**
- Scenario: `close_idle_connections()` runs between the generation check and the append, or between `_borrow` and the generation read. The connection stays idle until the next use or garbage collection. There is no test.
- Closes it: recheck the generation after the append, and read it before `_borrow`.

**V8. INFO | Small leftovers**
- `LKW/scripts/run-lkw-background-task-proof.bat:116` tells the reviewer to look at `intergrax.tasks`; tasks are now on the derived topic.
- `LKW/host/background_worker_constructor.py` (about line 41): the docstring says three routing arguments; there are two.
- `LKW/file_watcher/sidecar.py:660-665` reports any host environment failure as `message_bus_initialization_failed`.
- An existing tenant topic that the broker created with 3 partitions keeps them (`confluent_kafka_topic.py:29-30`).

**V9. INFO | `intergrax/runtime/nexus/artifacts/retention.py:237-253` | The sweep task has no tenant check**
- Scenario: a sweep record on A's topic naming an uncovered tenant B is executed by A's worker for B, not refused. It works on this host's own artifact store and goes through the audited retention sweeper.
- Closes it: call the coverage check before the sweep.

## Point 2: tenant binding of the message bus tools

This is right.
- **Enqueue:** the tool argument cannot choose another tenant. `intergrax/tools/providers/message_bus/service.py:49-54,75` raises `producer_identity_required` unless the governed task's tenant equals the argument.
- **Status, result, list, cancel, purge:** all go through the run-tenant handler (`handlers.py:36-55`). It refuses a missing or different tenant and rewrites the input to the run tenant (`intergrax/tools/core/run_tenant_handler.py:61-71`). I found no way to read, list or cancel another tenant's tasks.
- **Wiring:** `LKW/host/factory.py:176-181` sets the bus on the same context object the handlers hold.

## Point 3: foreign records and start refusal

- **Blocks or loops:** no path found. Only a fault that could not be recorded stops the worker without a commit, which is intended.
- **Dropped silently:** a message that cannot be decoded, or has no tenant or task id, is logged and committed without a status row. The silent case is the genuine job in V1.
- **Wrong tenant:** an ingest record of an uncovered tenant fails with `tenant_not_covered_by_artifact_retention`. One of a covered non-host tenant fails with `host_tenant_mismatch` (`intergrax/runtime/task/host_tenant_gate.py:33-35`). The exception is the sweep (V9).
- **Start refusal:** correct in both postures. Fail-closed worker and watcher refuse, and a laboratory host does not. The watcher tenant is checked only when the watcher is enabled.
- **Shipped configuration:** the refusal breaks none that I read. `.env.example` leaves the Slack tenant and bootstrap list blank and does not set a watcher tenant (default empty, `LKW/host/settings.py:149`). `file-watcher-e2e.compose.yml:26-27,80,84,88` uses one tenant throughout.

## Point 4: PostgreSQL connection reuse

- **State leak:** none found. An uncommitted transaction is rolled back on return. `DISCARD ALL` runs before reuse and clears role, settings, advisory locks, temporary tables and prepared statements. `search_path` is set again on every borrow (`session.py:273-301,379,393`). Client-side preparation is off (`:392`).
- **Replay:** none. The check runs before any caller statement, and a failure in the caller's block or commit is raised and the connection discarded (`:357-362`).
- **Threads, fork, cap:** right. `deque.pop` gives a connection to one thread only. Inherited connections are neither reused nor closed (`:190-194`). Surplus ones are closed (`:251-262`).
- **Restart or silent server:** right on borrow, which is time-limited and drops the other idle connections (`:386-388`). Not limited on return (V5). Close during use: V7.
- **Other users:** behaviour unchanged. Reuse is off by default, and only `document_store/postgresql/bundle.py:46-50` turns it on. The default path keeps open, `search_path`, use, close (`:345-354`).

## Point 5: tests

**Would still pass without the repair**
- `test_worker_of_a_laboratory_host_covers_a_watcher_of_another_tenant`
- `test_watcher_starts_for_the_host_tenant_and_on_a_laboratory_host`
- `test_sweeps_of_every_swept_tenant_are_executed` (probably)
- The crash and claim tests in `test_document_store_queue_delayed_index.py`; the author says this. One of them also accepts that the crash never fired for the bound claimer.

**Important paths without a test**
- V1 to V5 and V7, and an agent enqueueing through the HTTP host. `test_lkw_http_host_message_bus.py` covers the proof route only.
- `DISCARD ALL` against a real server: the reuse tests use fake connections.
- The changed proof scripts and the compose start order.

**Weakened or removed assertions**
- None found. The receipt test now expects the derived topic, which is stricter.
- `test_kafka_worker_owner_handover.py` tested the removed mechanism. Its remaining intent, that a foreign record fails visibly and is committed, is kept in `LKW/tests/host/test_lkw_background_foreign_tenant.py`. There is no equivalent at worker level under `tests/unit/queueing`.

## Point 6: statements that are not true

- **`FIXO_RECORD.md`, F6:** "the retention check refuses the padded id before an ingest effect" is false for the envelope tenant (V4). A padded payload tenant is refused, but by the handler's own mismatch check.
- **`FIXO_RECORD.md`, F2:** "A host that is not fail-closed is unchanged" holds only for the start refusal. Removing the hand-over also changes a laboratory host, where such a record now ends FAILED.
- **`PG_CONNECTION_REUSE_RECORD.md`:** "concurrency is not limited" holds for the connection provider only. The document store runs almost all operations under one lock (`document_store/postgresql/client.py:59`), so a borrow check of up to 10 s by default blocks the whole store instance.
- **`FIXN_RECORD.md` and the changed product documents:** I found no false statement in what I read.

## Limits of the review

- No test was run by me, and no real Kafka, Redis, PostgreSQL or DynamoDB was used. Statements about their behaviour come from reading the code and general knowledge of these systems.
- The proof scripts and compose files were read, not started. V3 depends on start timing that I did not observe.
- For V9 I did not trace the sweeper's deletion rules or the full set of artifacts it could reach.
- The missing `KafkaTaskQueue.close()` is known and is not reported here.
- This is an advisory review, not a G6 or certification result.

DONE: FIXN, FIXO and PGC each ACCEPTED WITH FINDINGS; no HIGH or MEDIUM, 6 LOW (V1-V6), 3 INFO (V7-V9); F6, F9 and F16 stay open as low residuals; no test was run by the reviewer.

---

## Disposition by the orchestrator (not part of the review)

- V1, V2, V3, V4, V8, V9 and the untrue statements in `FIXO_RECORD.md`: repaired in ECS-S5-42-FIXQ. V6 is examined there; it is repaired only if no caller relies on enqueueing the same id again.
- V5, V7 and the statement in `PG_CONNECTION_REUSE_RECORD.md`: repaired in ECS-S5-34-PGS.
- F6 is repaired with V4. F9 and F16 stay as low residuals with the reasons confirmed above; they are listed in the register.
