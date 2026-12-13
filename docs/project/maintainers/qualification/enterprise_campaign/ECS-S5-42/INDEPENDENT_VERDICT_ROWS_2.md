# ECS-S5-42-V3: independent read for TLXV3-NV-5

- **Specification:** `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, section ECS-S5-42
- **Register row:** TLXV3-NV-5
- **Revision ordered:** `3d5acd8992d86139326e2954fae926062d2d8bc0`. The session-start snapshot showed HEAD `3d5acd899`. I had no shell, so I could not confirm that every file read equals that commit.
- **Diff read:** `f3ae49ef4..202c4e8b8`, from the supplied `changes.diff`
- **Method:** reading and searching only. No test or probe was run, so every finding is **from reading**.
- **Paths:** relative to the repository root `D:\Projekty\intergrax`

## 1. Verdict

**TLXV3-NV-5: SETTLED WITH RESIDUE.**

- **Read complete:** all 39 listed files and all their hunks were read. I also read the five budget files that V2 named as unread and that `FILES.txt` omits.
- **Result:** no HIGH finding, four MEDIUM (F1 to F4) and nine LOW (F5 to F13).
- **Needs an owner:** F1 to F4 each need a fix or a disposition. F1 is the one production can reach without a new vendor or a new host tool contract.
- **Not covered:** the limits in section 7 remain. This is not a G6 statement.

## 2. MEDIUM findings

### F1. Budget ledger releases the hold on units a live reservation has already spent
`intergrax/runtime/execution/budget/ledger.py:471-482`, also 549-558 and 560-569. Outside the 39 files.

There are three faults in how reservation holds are booked.

**a. Spent units disappear from the root pool.**
- The root hold is `allowance - consumed - child_reserved`. A reserved child's consumption reaches the root totals only on release (268, 563).
- While the child runs, its spent units count as neither held nor consumed.
- *Scenario:* the root limit is 10 tool calls. Child A reserves 10 and uses 10, and is still running. Root availability reads 10 again, so child B can reserve and use 10 more. After both release, the run has used 20 of 10.
- A nested reservation has the same effect, because `child_reserved` is subtracted too. `tests/unit/runtime/execution/budget/test_child_execution_budget.py:144` pins this: root 100, child 30, grandchild 10, and it asserts 80 available. The exclusive hold means 70.

**b. A reservation under a shared parent is booked on the wrong record.**
- `_apply_child_reservation_to_parent` writes to the direct parent, even when that parent is SHARED and the backing is a RESERVED ancestor.
- *Scenario:* R reserves 10, and S is shared under R. Two children of S can each reserve and use 10, because R's remaining amount never drops.

**c. A nested reservation in another dimension blocks its parent.**
- *Scenario:* P reserves only LLM calls, and its child C reserves 3 tool calls. P's remaining tool calls become -3.
- `_usage_fits` compares every dimension, so P's next LLM call is refused (`0 <= -3` is false).
- If C used tool calls, the refusal continues after C's release. C's tool-call hold is also invisible at the root.

**Reach**
- `intergrax/runtime/nexus/execution/graph_executor.py:912-927` creates reservations from `node.delegation.max_llm_calls` and `max_tool_calls`. Nodes run concurrently (707, 768, 1650, 1684).
- The production default budget is finite (`production_budget_policy.py:21`).
- (a) needs a delegated node with a limit running beside a node that starts or spends later.
- (b) and (c) need nested children. I did not trace a production graph that nests them.

**Attempts to disprove**
- `BudgetEnforcer` (`budget_ticks.py:72-82`) counts only the current `RuntimeState`'s tool traces, so it does not see the overrun across nodes.
- The other ledger tests read root availability either before consumption, or after release or redelivery.

**Smallest fix**
- Hold the full `allowance` of each unreleased top-level reservation at the root.
- Book `child_reserved` on the resolved backing record.
- Compare only the dimensions in the record's scope, and book other dimensions on the ancestor that owns them or on the root.
- Change the assertion at line 144 to 70.

**Tests that settle it**
1. Root `max_tool_calls=100`. Reserve 30, consume 8, do not release. Assert root availability is 70 (expected today: 78).
2. Root 10. A reserves and consumes 10. Assert that B's reservation of 10 raises (expected today: granted).
3. R reserves 10, S is shared under R. Reserve 10 twice under S. Assert that the second raises (expected today: granted).
4. P reserves `max_llm_calls=5`, its child reserves `max_tool_calls=3`. Assert that P can consume one LLM call (expected today: refused).

### F2. Effect admission is skipped on every physical attempt after the first
`intergrax/runtime/nexus/tools/invoker.py:1935`. Outside the 39 files, but it decides whether the in-scope ledgers' flag is true.

The code is `if physical_attempt_sequence != 1 or pre_effect_claim is None: return`.

**Scenario**
1. Attempt 1 fails before or during the admission write, for example on a locked SQLite file, a Redis connection error or a `StaleClaimError`.
2. The policy loop catches it (1532, 1555). Attempt 2 submits the effect with no admission and no fence check.
3. The row stays STARTED with `external_effect_may_have_started` false.
4. The host dies. Reentry (`reentry_coordinator.py:352-362`) calls `reconcile_abandoned_pre_effect_not_started` (`sqlite_idempotency_store.py:511-558`, `redis_idempotency_store.py:291-318`).
5. That call deletes the row as "not started", and the tool runs a second time.

**What limits it**
- Without a crash, a failed attempt is still recorded as UNCERTAIN, because the in-memory boundary is set after submit.
- A normal claim on an expired row also gives UNCERTAIN.
- With an external operation store and no dependency boundary, attempt 2 is blocked.

**Reach**
- The invoker and the reentry coordinator are wired in production (`execution_bound_catalog_tool_composition.py:124-207`).
- The scenario needs a retry-safe tool contract, an idempotency key and `max_attempts > 1`. No tool in `intergrax/`, `applications/` or `agents/` declares one today, so a host must supply it.

**Smallest fix**
- Remove the `!= 1` condition. Both stores already accept a repeated admission by the same owner.
- Do not retry on `StaleClaimError`.
- Fix F3 in the same change, because admitting redrive rows would open the F3 window in SQLite too.

**Test that settles it**
1. Use an idempotent contract, `max_attempts=2`, the SQLite ledger, and a coordinator whose first `admit_external_effect_may_have_started` raises `sqlite3.OperationalError`.
2. Inside the tool handler, assert that `external_effect_may_have_started(tenant, key)` is true (expected today: false).
3. Without completing, call `reconcile_abandoned_pre_effect_before_retry` and assert that the row survives (expected today: deleted).

### F3. Redis redrive reconcile is not atomic (latent)
`intergrax/distributed/providers/redis_idempotency_store.py:559-594`

The method runs `hgetall`, checks in Python, then deletes unconditionally.

**Scenario**
1. Dispatches A and B of one redrive both read the old UNCERTAIN row.
2. A deletes it and claims. B then deletes A's new claim and claims.
3. `mark_physical_running` is a compare-and-set on the external operation, so only one effect runs.
4. The loser writes a COMPLETED "failed before external effect" result. The winner's completion gets `StaleClaimError`.
5. The ledger now replays "not started" for an effect that happened.

**Attempts to disprove**
- A double effect is disproved by the compare-and-set.
- SQLite (`sqlite_idempotency_store.py:560-627`) is transactional and safe today, but only because of the F2 gap.

**Reach:** no production caller of `invoke_sanctioned_physical_redrive` (`invoker.py:2185`) was found, only tests. It is MEDIUM once wired.

**Smallest fix:** one Lua script that checks schema, identity, status and flag before `DEL`. Both stores should refuse a STARTED row with a live lease.

**Test that settles it:** use a fake Redis whose `hgetall`, after returning the UNCERTAIN row, deletes it and claims as A. Run B's reconcile and assert that A's claim still exists.

### F4. Cassandra is declared restart-durable, but its query truncates silently
`intergrax/integrations/providers/document_store/cassandra/adapter.py:29-32` (new in the range) and `:66-83` (older)

The new declaration lets Cassandra pass the durability gates, for example `queue_worker_wiring.py:79-90`. Its `query` has four gaps:
- It returns at most `limit` rows, with no `next_cursor` and no truncation signal.
- It ignores `row_key_upper_bound`.
- It raises on any cursor.
- It has no `sort` or `data_equalities` parameters.

**Scenarios**
- A runtime event partition over 5000 rows reads as a complete but partial timeline (`document_backed_runtime_event_store.py:577-602`).
- Integration pin provenance does the same past 1000 rows (`applications/_shared/integrations/persistence.py:972-1014`).
- `claim_pending` (`document_store_task_queue.py:716, 814`) sees only the first page. Blocked rows there can hide later tasks from the colocated worker.

**Reach:** only a host that selects Cassandra through its integration profile. Correlation queries on Cassandra fail closed.

**Smallest fix:** fetch `limit + 1` rows and raise, or return a real cursor, when more exist. Raise on an unsupported `row_key_upper_bound`.

**Test that settles it:** use a fake session holding `limit + 1` rows. Assert that `query` returns a `next_cursor` or raises. `test_cassandra.py` has no such case.

## 3. LOW findings

| Id | Location | Defect and scenario | Reach | Smallest fix |
|---|---|---|---|---|
| F5 | `redis_idempotency_store.py:322-328` | The key encoding changed for tenants containing `:` or `%`. Their old rows are no longer found, so a completed or uncertain operation can run again. Old and new hosts do not exclude each other in a rolling deploy. The change is deliberate (NT-10), but its record does not cover existing rows. | Redis hosts with such tenant ids | Read the old key and refuse or migrate, or require a drain in the release note |
| F6 | `correlation_query_persistence.py:116-137, 231-262`; `correlation_persistence.py:49, 279` | All tenants share one partition, and rows are decoded before the tenant filter. One corrupt row of any tenant breaks the pages that cover it and aborts backfill. | No production caller found | Filter by tenant in the store query, or skip and count bad rows |
| F7 | `subprocess/provider.py:257-297` | A completed worker response with mismatching provider ids is reported FAILED, although the worker ran. | Not constructed in production | Report UNKNOWN, as at 240-255 |
| F8 | `local_provider.py:117-161` | A timeout or any exception is reported FAILED, although the delegate may have had effects. | Not constructed in production | Report UNKNOWN once the delegate has started |
| F9 | `postgresql/adapter.py:170-174` | `_cancel_lock` is held across a blocking `conn.cancel()` with no timeout. A late cancel can hit the next statement or COMMIT. | PostgreSQL hosts on cancellation | Bound the cancel and tie it to the statement |
| F10 | `sqlite_provider_invocation_store.py:214-244` | Schema creation runs in autocommit. A crash midway or two parallel first starts leave an "incomplete schema" refusal. It fails closed. | First start only | `BEGIN IMMEDIATE`, then recheck |
| F11 | `compensation_queue_worker.py:33-69` (outside the 39) | Up to 100 jobs are claimed under one 300 s lease and run in sequence. An exception aborts the loop. The remaining jobs become UNCERTAIN and never run automatically. No double execution. | Compensation worker | Claim one at a time, or isolate failures per job |
| F12 | `budget/persistence.py:480-503` (outside the 39) | Mutating the ledger and persisting it are not one locked step. Two threads in one run can persist the same state twice; the second gets `StaleRunBudgetSnapshotWriteError` although its charge was stored. A retry then charges twice. It fails closed. | Durable budget with consumption from threads; no concrete production pair traced | One lock across mutate and persist |
| F13 | `budget/persistence.py:505-518` (outside the 39) | After a stale write, a superseded attempt adopts the newer attempt's state and bytes. If its caller swallows the error, its next write succeeds under the old attempt id, drops the live attempt's records and makes the live attempt's next write fail. | Durable budget with a zombie attempt; swallowing caller not traced | Mark the old ledger as fenced and refuse all later writes |

**Tests for F12 and F13**
- **F12:** use a store whose compare-and-set blocks the first thread until the second has consumed. Assert that neither call raises.
- **F13:**
  1. Open attempt 1, then attempt 2 of the same run.
  2. Let attempt 1 consume twice, catching the first error.
  3. Assert that the second call also raises.

## 4. INFO notes

- **`redis_idempotency_store.py:573-585`:** this read, like `get_status` and `get_completed_result`, assumes a client that returns bytes.
- **`queue_worker_wiring.py:234`:** this opens the default SQLite checkpoint store. Both current host callers do the same, so it only matters for a host with another path or PostgreSQL. The two new stores are not closed if worker creation raises.
- **`checkpoint_store.py:206-209, 274`:** corrupt payloads raise raw JSON or validation errors instead of `CheckpointDurableCorruptionError`. The payload revision is not compared with the column.
- **`sqlite_decision_checkpoint_persistence.py:174-185`:** a save with `expected_revision=None` does not raise the revision. The only caller passes one.
- **`long_running/store.py:251-292`:** a NULL-revision row from an old host during a rolling upgrade causes a startup refusal. It fails closed.
- **`sqlite_provider_invocation_store.py:476-515`:** an outcome is accepted without an intent row.
- **`activation_store.py`:** `persist_hook` is skipped on first activation (141, 202), and no hook is wired today. Line 210 compares re-encoded bytes rather than stored bytes.
- **`delegated_execution_provider.py:357-365`:** the request digest omits `tenant_id`.
- **SQLite and Redis ledgers:** they report a different operation on an active claim differently (blocked versus conflict).
- **`compensation_queue_store.py`:** the in-memory enqueue overwrites an existing job. The writer checks first.
- **`sqlite_task_memory_store.py`:** `list_records` does not escape `%` and `_` in LIKE.
- **`experiments/store.py`:** `set_decision` reads notes outside its write transaction.
- **`postgresql/adapter.py:74-77`:** `execute` does not roll back on error. This is older than the range.
- **`budget/persistence.py:297-306`:** the snapshot decoder accepts NaN, negative and boolean values as totals.

## 5. Candidates disproved

- **Double effect in a concurrent redrive:** stopped by the compare-and-set in `mark_physical_running`.
- **Claim fence reuse:** the owner is a fresh UUID per invocation.
- **Experiment budget:** it refuses unavailable, unknown, stale and exhausted states.
- **Silent in-memory fallback in the worker:** production refuses an in-memory ledger, a non-durable store and an eager worker.
- **`long_running/store.py` claims:** they are transactional and fenced.
- **Delegated status, continuation, control and cursor code:** tenant-scoped, and it reports UNKNOWN where the outcome is unknown.
- **In-memory active profile pointer:** documented as deliberate.

## 6. Coverage

The order says 38 files. `FILES.txt` and `changes.diff` both contain **39**, and all 39 are listed. "Full" means every hunk and the whole current file were read.

| # | File | Read |
|---|---|---|
| 1 | `intergrax/agents/persistence/checkpoint_store.py` | Full |
| 2 | `intergrax/agents/persistence/compensation_queue_store.py` | Full |
| 3 | `intergrax/applications/_shared/profile_resolution/activation_store.py` | Full |
| 4 | `intergrax/applications/_shared/profile_resolution/persistence.py` | Full |
| 5 | `intergrax/applications/_shared/queue_worker_wiring.py` | Full |
| 6 | `intergrax/applications/_shared/unwired_queue_worker_refusal.py` | Full |
| 7 | `intergrax/contracts/delegated_execution_invocation_binding.py` | Full |
| 8 | `intergrax/contracts/delegated_execution_provider.py` | Full |
| 9 | `intergrax/contracts/delegated_execution_query.py` | Full |
| 10 | `intergrax/contracts/provider_invocation_store.py` | Full |
| 11 | `intergrax/distributed/providers/redis_idempotency_store.py` | Full |
| 12 | `intergrax/experiments/store.py` | Full |
| 13 | `intergrax/integrations/contracts/document_store_process_durability.py` | Full |
| 14 | `intergrax/integrations/providers/delegated_execution/subprocess/provider.py` | Full |
| 15 | `intergrax/integrations/providers/document_store/cassandra/adapter.py` | Full |
| 16 | `intergrax/integrations/providers/document_store/mongodb/adapter.py` | Full |
| 17 | `intergrax/integrations/providers/relational_store/postgresql/adapter.py` | Full |
| 18 | `intergrax/memory/stores/sqlite_trusted_experience_store.py` | Full |
| 19 | `intergrax/runtime/adaptive/agent_design_search/experiment_budget.py` | Full |
| 20 | `intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py` | Full |
| 21 | `intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py` | Full |
| 22 | `intergrax/runtime/execution/compensation_side_effect.py` | Full |
| 23 | `intergrax/runtime/execution/delegated_execution/context_projection.py` | Full |
| 24 | `intergrax/runtime/execution/delegated_execution/continuation_service.py` | Full |
| 25 | `intergrax/runtime/execution/delegated_execution/correlation_persistence.py` | Full |
| 26 | `intergrax/runtime/execution/delegated_execution/correlation_query_cursor.py` | Full |
| 27 | `intergrax/runtime/execution/delegated_execution/correlation_query_persistence.py` | Full |
| 28 | `intergrax/runtime/execution/delegated_execution/correlation_service.py` | Full |
| 29 | `intergrax/runtime/execution/delegated_execution/durable_control_service.py` | Full |
| 30 | `intergrax/runtime/execution/delegated_execution/local_provider.py` | Full |
| 31 | `intergrax/runtime/execution/delegated_execution/service.py` | Full, for context; lines 60-303 are V2's and were not re-reviewed |
| 32 | `intergrax/runtime/execution/delegated_execution/status_service.py` | Full |
| 33 | `intergrax/runtime/execution/sqlite_decision_checkpoint_persistence.py` | Full |
| 34 | `intergrax/runtime/execution/trace_persistence_models_bridge.py` | Full |
| 35 | `intergrax/runtime/governance/contracts/stage_approval.py` | Full |
| 36 | `intergrax/runtime/human/store.py` | Full |
| 37 | `intergrax/runtime/long_running/store.py` | Full |
| 38 | `intergrax/runtime/task_memory/stores/sqlite_task_memory_store.py` | Full |
| 39 | `intergrax/runtime/tools/sqlite_idempotency_store.py` | Full |

**Also read in full, outside the list:** `consumption.py`, `ledger.py`, `models.py`, `persistence.py` and `policy.py` in `intergrax/runtime/execution/budget/`. They are not in the supplied diff, and I could not check whether they changed in the range. F1, F12 and F13 may therefore be older than it.

Callers and tests outside the list were read only in the parts needed to judge a finding.

## 7. Not verified

- Nothing was executed. F1 to F4, F12 and F13 have exact tests above.
- No real Redis, PostgreSQL, Cassandra or MongoDB behaviour was checked.
- V2 read `colocated_worker.py` and `background_tasks/active_work.py` only in part. Neither is in my list, and I did not complete them.
- The rest of the 208-file set, outside V2's filter and these files, was not read.
- "No production caller" statements rest on searches of `intergrax/` and `applications/`. A host outside this repository could differ.

DONE: ECS-S5-42-V3
