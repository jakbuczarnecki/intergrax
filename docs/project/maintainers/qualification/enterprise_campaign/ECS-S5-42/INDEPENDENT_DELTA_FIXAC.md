# Independent delta review: FIXAC

- Reviewed revision: `77b64f08dc6c08c08c71122221cb30eda83cf810` on `ec-integration`
- Working tree read: `D:/Projekty/_wt/intergrax/ec-integration`
- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, item ECS-S5-42-FACV
- Reviewer: AI session, independent of the author; not an external audit
- Method: reading only. I ran no tests, linters, type checks or brokers.

## Summary

I found no HIGH or MEDIUM defect. All six repairs remove the defect they were written for. Four carry findings. One LOW finding (AC-3) is introduced by the change. One (AC-2) is older behaviour that the change makes last longer. AC-1, an older race in the Kafka task index, contradicts a sentence in the record.

| Repair | Finding repaired | Verdict |
|---|---|---|
| 1. Kafka enqueue | AA-1 | ACCEPTED WITH FINDINGS |
| 2. File watcher settled failure | AA-2 | ACCEPTED WITH FINDINGS |
| 3. Dashboard tenant guard | AB-1 | ACCEPTED WITH FINDINGS |
| 4. Invoker refusal trace | INV-1 | ACCEPTED |
| 5. Context hook before the shared write | AUDC-OBS-CONTEXT-HOOK (A16) | ACCEPTED |
| 6. Host tenant required on fail-closed postures | TEN3-F5 (A23) | ACCEPTED WITH FINDINGS |

## Verdict per repair

### 1. Kafka enqueue (AA-1): ACCEPTED WITH FINDINGS

The unconditional write of PENDING is gone. `kafka_task_queue.py:100-193` now uses compare-and-set against the status it read. I checked these interleavings:

| Interleaving | Result |
|---|---|
| Task already settled before the repeat | Returns the handle, publishes nothing. Correct. |
| Worker settles between the read and the write | The CAS loses, the re-read sees a terminal status and the handle is returned. Correct. |
| Worker starts between the read and the write | The CAS loses and RUNNING is kept. The duplicate message is published. |
| Worker is RUNNING at the read | No status write. The duplicate message is published. |
| Crash after the status write, before publish | A retry finds PENDING and publishes again. A missing index row is added. |
| Crash after publish | A retry publishes a duplicate; the status is not reset. |
| PENDING to PENDING CAS, worker moves afterwards | The worker's later writes win. Correct. |

The worker writes its result and index first and its status last, so a terminal status seen by the enqueue means the result is stored. The Redis and SQLite `compare_and_set` implementations are consistent with this use. The SQLite one is atomic within one process lock and connection.

The status key is closed for a repeat against one worker. The task index is not (AC-1).

### 2. File watcher settled failure (AA-2): ACCEPTED WITH FINDINGS

- A change whose repeated token points to a settled failure stays pending and is not recorded as accepted.
- It does not starve later changes: a new change alters the batch token, so the next batch is published.
- Deleting the failed file clears it.
- After a restart the pending set is restored from the checkpoint and both clocks start again.
- One unreadable file does not fail the good files of the same batch (`agents/local_indexer/steps/index_job.py:193-243`).

The effects on debounce and reporting are AC-2, AC-3 and AC-4. The limits of the repair are AC-5.

### 3. Dashboard tenant guard (AB-1): ACCEPTED WITH FINDINGS

- `/unified` and `/governance` are both guarded. `/health` stays open and returns only a status and the host id.
- No verified tenant gives 401 `authenticated_tenant_required`. A foreign tenant gives 403 `host_tenant_mismatch`. An invalid key gives 401. No refusal names the served tenant.
- The guard is complete wherever the host binds a tenant. Where it binds none, nothing is compared (AC-6).

### 4. Invoker refusal trace (INV-1): ACCEPTED

At `invoker.py:1052-1103` the exception type and reasons are unchanged and the condition is logically equivalent, so nothing refused before is now allowed. `except Exception: pass` surrounds only the trace event; the refusal is raised after it in every case. A broken trace store therefore costs the event, not the refusal.

Some neighbouring refusals still emit no event: the later NOT_CONFIGURED raises (1134-1149, disclosed in the record) and the autonomy refusal (1072-1073). Both are older.

### 5. Context hook before the shared write (AUDC-OBS-CONTEXT-HOOK): ACCEPTED

- With `persist_shared=False` the builder returns the same bundle. `SharedTaskContext` has no time-dependent or random defaults, so the returned and stored contexts are equal.
- The asynchronous path writes the shared context once, after the after-hook. A block leaves nothing stored.
- Both callers (`graph_executor.py:849` and `:1265`) use the returned bundle and handle `UAEPBlockedError`. I found no caller that relied on the early write.

### 6. Host tenant required (TEN3-F5): ACCEPTED WITH FINDINGS

- The blank-tenant refusal is the first check in `execute` (`host_tenant_gate.py:92-118`) and also covers resume and restore.
- `harness_host_runtime.py:858-863` sets the requirement from `wiring_fails_closed`, so lab hosts are unchanged.
- I found no way around the gate in the default composition:
  - `NexusWorkerExecution` already rejects a blank host tenant at construction (`nexus_worker_execution.py:146-147`). The record's "Not covered" line is more pessimistic than the code here.
  - The scenario runtime baseline, the only user of the separate orchestration composition, validates its own tenant and matches it per request.
- The remaining Governed Contractor mode is disclosed (AC-7).

**The record's claim that hosts could not compose at the base either.** The record says generated product hosts and a strict `HarnessApplication` did not compose even before this change. It is stated honestly and with its limits. The code agrees with it: neither the generated factory (`scaffold/new_application_product.py:573-592`) nor `harness/app.py:173-184` passes a document store. I composed neither, so this is a consistency check, not a confirmation. As a result, repair 6 has no end-to-end evidence for those two kinds of host.

## Findings

Paths are relative to the working tree above.

| Id | Severity | File:line | Concrete failure scenario | Origin |
|---|---|---|---|---|
| AC-1 | LOW | `intergrax/queueing/providers/kafka/kafka_task_queue.py:137-148` | Two first enqueues of one run id overlap. A wins the CAS from "no status" and pauses. B sees PENDING and publishes. The worker finishes and indexes SUCCEEDED. A resumes and, because its own read was "no status", indexes PENDING. The status says SUCCEEDED and the index says PENDING. If A's publish fails, or the worker drops A's duplicate as settled, nothing corrects the row: listings are wrong and `purge_completed` never removes the task. The `is_task_indexed` check followed by a write has the same gap. The record's statement that the worker's status in the index is not overwritten does not hold here. | Older race, narrowed but not closed |
| AC-2 | LOW | `intergrax/file_watcher/runtime.py:389-399`, `456-473` | A settled failure for `a.pdf` stays pending past `max_batch_wait` (default 10 s). The first-pending clock is not reset, so every later change is due at once. A large `b.pdf` still being copied is published on the next cycle without the debounce, and a partial file is ingested. Further writes trigger another ingest, so it normally corrects itself. | Older clock behaviour; FIXAC makes the condition last until a file changes |
| AC-3 | LOW | `intergrax/file_watcher/runtime.py:507-521`, `535-538` | The watcher publishes a new task and the worker fails it before the watcher reads the status. The watcher reports `background_ingest_task_settled_failed`, documented as "nothing was published", and prints no enqueued record. The operator is told that a task which ran was never published. | Introduced by FIXAC |
| AC-4 | INFO | file watcher `sidecar.py:477-481` | One permanently bad file and no other change: the same warning is logged on every poll cycle without end, also after a restart. Other warnings are buried. Disclosed in the record. | Introduced by FIXAC |
| AC-5 | INFO | `intergrax/file_watcher/runtime.py:456-521` | (a) Pending is cleared at the first accepted enqueue. A task that fails later is noticed only if the same token is enqueued again. (b) Bad `a.pdf` is pending and good `b.pdf` arrives. The combined batch has a new token and is accepted, and pending is cleared. The indexer reports `ingest_complete` with `failed=1` in the summary, and `a.pdf` is not retried until it changes. (c) An unreadable status counts as accepted (disclosed). | Mostly older; limit of the repair |
| AC-6 | LOW | `applications/governed_contractor_application/host/factory.py:403-411`; `intergrax/applications/_shared/product_observability_dashboard_wiring.py:268` | A non-strict Governed Contractor host has no API keys and no serving binding, but an identity provider is configured. The host tenant is empty, so nothing is compared. A caller verified for any tenant reads the operator tenant's totals, although the host knows that tenant (`app_id`). The record discloses that this mode compares nothing. | Older, remains after FIXAC |
| AC-7 | INFO | `applications/governed_contractor_application/host/factory.py:135-151`, `200` | In the same mode the host binds no tenant gate, so a task naming any tenant is executed. Disclosed in the record and described as deliberate in the docstring. | Older |
| AC-8 | INFO | `intergrax/scaffold/new_application_product.py:573-592`; `dispute_sim` `.env.example:110`; `legal` `.env.example:190` | An owner upgrades a customised, already generated product host that does compose and passes no tenant. It starts normally and then refuses every task. The record says only to set the host tenant, but an older generated factory has no such setting, so its code must be edited. Likewise, the dispute_sim and legal documents describe the tenant as needed only for STRICT, while the PRODUCT profile now needs it too. | Introduced by FIXAC (upgrade note and documentation gap) |
| AC-9 | INFO | `intergrax/queueing/providers/kafka/kafka_task_queue.py:122-152` | A repeat loses the CAS to a worker that has just settled the task. ENQUEUE_REQUESTED is emitted and no ENQUEUED follows. A monitor that pairs the two events reports a lost enqueue. | Introduced by FIXAC |
| AC-10 | INFO | Kafka race tests in `test_kafka.py` | The race test checks that an index row exists, not its status, and its simulated worker writes no index. A regression that leaves the index at PENDING (AC-1) would pass. | Introduced by FIXAC (coverage gap) |

## Suggested follow-up

None of these needs to block acceptance of the batch.

1. AC-1: make the index write conditional on the current status, or never let PENDING replace a later index status. Correct the sentence in the record. Extend the race test as in AC-10.
2. AC-2: reset the first-pending clock when a settled failure is kept pending.
3. AC-3: tell "already settled before this enqueue" apart from "published and failed quickly", or soften the documented meaning of the reason.
4. AC-6: compare against the known operator tenant when no host tenant is bound.
5. AC-8: extend the upgrade note and the two host documents.

## Tests

- **Would the tests fail without the repair?** By reading, yes. They assert the behaviour that the repair adds. The Kafka cases inject the worker's move between the read and the write, for three settled outcomes, for RUNNING and for an unchanged index row.
- **Were existing assertions weakened?** I found none. The bound-fields assertion gained the new field and the hook-block tests gained assertions.
- **Did the TRACE-X pin change weaken the check?** No. The anchored lookup returns an unresolved marker when the call is missing or not unique, so a moved or removed call still fails the check.
- **Stubs.** The scaffold and harness tests use stubs instead of a composed host. The record says so.

## What I did not check

- I ran no tests. The record's red and green counts, and its 14 stops caused by missing packages (`confluent_kafka`, `chromadb`), are the author's claims.
- I used no live Kafka broker, Redis or SQLite store. The interleavings come from reading.
- I composed no host. I did not verify whether non-strict dispute_sim or legal hosts compose without a tenant, or whether Governed Contractor composes with an identity provider and no API keys. AC-6 depends on the latter, and the dispute_sim and legal part of AC-8 on the former.
- I did not check which HTTP status a generated product host returns for a refused tenant. The scaffold does not register the 403 handler that the in-repository hosts use.
- I did not establish what happens when a purged run id is used again while a background re-entry terminal record survives. The worker would return without writing a status, so the task could stay PENDING. I did not confirm that the ingest worker writes such a record.
- I did not check consumers outside this repository.
