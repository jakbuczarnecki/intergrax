# Independent review of FIXAA, FIXAB and the tool invoker repair

**Item:** ECS-S5-42-FAAV
**Specification:** `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`
**Reviewed revision:** `0a7392800f25838009bcfb6a0a377ca5a23fef07`, worktree `D:\Projekty\_wt\intergrax\ec-integration`
**Commits:**
- FIXAA `0fd3deb7a8e1ee80a1e1a794d5e4d29cdb4777b0`
- FIXAB `4b0c4ff979eee59417b211e809edbff73846fe69`
- Invoker `c0c9d75143d93384a1e0c70fa32ef739e0b43a39`

AI session, not an external audit. Read only. I ran no test, linter, broker or database. I judged the tests by reading them. This document sets no qualification status.

File paths below are relative to the worktree named above.

| Diff | Verdict | Findings |
|---|---|---|
| FIXAA | ACCEPTED WITH FINDINGS | 1 MEDIUM, 4 LOW, 3 INFO |
| FIXAB | ACCEPTED WITH FINDINGS | 1 LOW, 4 INFO |
| Invoker repair | ACCEPTED WITH FINDINGS | 1 LOW, 4 INFO |

## 1. FIXAA: worker coverage and Kafka run id

**Verdict: ACCEPTED WITH FINDINGS**

- **Repair.** Worker coverage is repaired, apart from two gaps the record names. The Kafka defect is repaired for calls that follow one another. It is not repaired for a repeat that runs at the same time as the worker (AA-1).
- **Security.** I found no weakening of tenant isolation or fail-closed behaviour.
- **Callers.** I found no caller that stops working in the wiring the product uses. Some callers change behaviour (AA-2 to AA-4).
- **Tests.** The reuse tests and the coverage tests would fail without the change. There is no test of the enqueue race, and no test of the watcher after a `FAILED` task.
- **Record.** The code matches the behaviour claims, except "a repeat of a settled task returns its handle; nothing is written", which fails in the AA-1 race. I did not check the test counts.

**AA-1 | MEDIUM | `intergrax/queueing/providers/kafka/kafka_task_queue.py:113-132` | A concurrent repeat can still reset a settled task**
- The status is read at line 113. `PENDING` is written at line 128 without a compare.
- Situation: a caller repeats an enqueue and reads `PENDING`. The worker then finishes and writes `SUCCEEDED` or `FAILED`. The caller then overwrites that with `PENDING` and publishes again.
- On redelivery the worker base (`broker_worker_base.py:259-260`) sees that a terminal result is already recorded. It returns without repairing the status.
- The task then shows `PENDING` for ever, and `purge_completed` never takes it. The handler does not run twice.
- Repair: write `PENDING` by `compare_and_set` against the status that was read. On failure, read again and return the handle if the task is settled. Add a test that settles the task between the read and the write.

**AA-2 | LOW | `applications/local_workspace_application/file_watcher/runtime.py:415-487` | The watcher reports work as enqueued when nothing was published**
- The run id comes from the paths and the change token.
- Situation: an ingest task ended `FAILED`. The host restarts from an older checkpoint and sees the same file version again. The queue returns the old handle.
- The watcher then reports `status="enqueued"` and logs `file_watcher_ingest_enqueued`. The file is not ingested.
- The loss shows only in the task status. Changing the file again heals it.
- Repair: let the enqueue output say "already settled, not published", and have the watcher log that as a warning. Name this path in the record.

**AA-3 | LOW | `applications/local_workspace_application/background_ingest/contracts.py:78-88` | The run id leaves out fields that are in the payload**
- `priority`, `requested_by`, `reason` and `correlation_id` are in the payload but not in the run id.
- Situation: an operator changes the configured priority, and the watcher sees the same file version again. The same run id now carries another payload, so the queue raises `kafka_task_queue_run_id_reused`.
- The watcher keeps the change pending and fails again on every cycle. This is logged as `enqueue_failed`, so it is not silent.
- Repair: include these fields in the run id, or leave them out of the submission digest.

**AA-4 | LOW, latent | `applications/local_workspace_application/workspaces/connected_source_sync_enqueue.py:217-332` | Connected-source repair would lose work on a Kafka bus**
- The repair re-enqueues the same operation id under a new generation. The run id stays the same.
- On a Kafka bus with a settled task, nothing would be published. The code would still record the new generation as enqueued, and the operation would stay `QUEUED`.
- The product does not use this wiring today. `serving/workspace_routes.py:741-747` passes no `existing_message_bus`, so the durable document-store queue is used. The only caller in the repository that passes one is a test.
- `sync_runtime.py:152,219` still accepts such a bus.
- Repair: put the generation into the run id, or refuse a bus that cannot re-run a settled run id.

**AA-5 | LOW | `intergrax/queueing/providers/kafka/kafka_task_queue.py:168-179` | Some submission records are never removed**
- The submission record has no expiry, and only the purge removes it. The purge works from the task index.
- Situation 1: the process dies after the digest write and before the index write. The run id then accepts only the same submission, and no purge can free it.
- Situation 2: the task index is trimmed at 5000 rows. Submission records of trimmed tasks stay for ever.
- Repair: give the record an expiry, or delete it when its index row is trimmed.

**AA-6 | INFO | `intergrax/runtime/task/worker_bootstrap.py:263-283` | The refusal comes late**
- The unrestricted handler is built and handed to `on_artifact_services` before the missing argument is refused. The composition still fails.
- Repair: check the argument first.

**AA-7 | INFO | Unrestricted composition is still importable**
- `intergrax.runtime.execution.agent_runtime_context.compose_worker_artifact_services` still gives an unrestricted handler without an explicit choice. The record says so.

**AA-8 | INFO | The vendor sync scheduler does not fit the Kafka queue**
- Its continuation uses the same run id with another payload, which the Kafka queue now refuses. The product wires a document-store queue there, so nothing breaks today.

## 2. FIXAB: dashboard, decision store opening and MongoDB paging

**Verdict: ACCEPTED WITH FINDINGS**

- **Repair.** The three stated defects are repaired. The MongoDB filter is correct within its stated limits.
- **Security.** Nothing is weaker than before. The dashboard is stricter.
- **Callers.** I found no broken product caller.
- **Tests.** They would fail without the change. The PostgreSQL and MongoDB tests use fakes, so real server ordering is not proven. No dashboard test uses a caller of another tenant.
- **Record.** With the correction in `FIXY_RECORD.md`, I found no false claim in the parts I checked.

**AB-1 | LOW | `intergrax/applications/_shared/product_observability_dashboard_routes.py:15-49` | The verified tenant is not compared with the host tenant**
- The route resolves the caller's tenant and then discards it.
- Situation: an identity provider issues tokens for several tenants. A caller of tenant B reads the dashboard of a host that serves tenant A, and gets tenant A's totals.
- The rating is LOW because only totals and flags leak. Question 3 lists them.
- Repair: compare the resolved tenant with the runtime tenant and return 403 on a mismatch, as `host_tenant_gate.py` does. Add a test.

**AB-2 | INFO | `intergrax/runtime/persistence/postgresql_opens.py:45-80` | An unreadable `public` table does not stop the opening**
- The store opens with one warning. Unread decisions may exist, and the process continues. The warning names the risk and the remedy.

**AB-3 | INFO | same file | Acknowledging does not silence that warning**
- The warning tells the operator to pass the acknowledgement. With it passed, the warning still appears when the table is unreadable.
- Repair: change the text or the condition.

**AB-4 | INFO | same file | The opener has no product caller**
- I found callers only in `tests/qualification/dist_scale_x` and in the unit test. The protection works only for a host that uses this opener.

**AB-5 | INFO | `intergrax/integrations/_shared/document_store_query_support.py` | A duplicate sort path is not refused**
- A query sorted by `a` ascending and then `a` descending is accepted. This was so before the change.

## 3. Tool invoker repair

**Verdict: ACCEPTED WITH FINDINGS**

- **Repair.** A side-effecting tool that no rule matches, with no authorization port, is now refused. This closes the defect on the invoker path. The catalog path behind TLXV3-F1 goes through the same invoker.
- **Security.** The change is stricter. I found no branch that became weaker.
- **Callers.** I found one product construction, `runtime_tool_invoker_composition.py:105`, and no breakage there.
- **Tests.** `test_ecs_s5_39_opp_no_rule_no_port.py` and `test_catalog_declarative_invoker.py:330` drive the real invoker. They would fail without the change.
- **Register.** `FIXED` is acceptable for both rows, with the wording remark in INV-2. I did not see the full notes of either row.

**INV-1 | LOW | `intergrax/runtime/nexus/tools/invoker.py:1074-1088` | Two refusals leave no trace event**
- The production refusal without a port, and the refusal for no applicable rule, raise an exception only. The gate at lines 951-967 also emits a diagnostic event.
- Situation: an operator looks in the trace for the reason a tool was blocked and does not find the authorization event.
- Repair: emit the same diagnostic event in both branches.

**INV-2 | INFO | `intergrax/runtime/policy/declarative_enforcer.py:99-109` | The enforcer itself still allows when no rule matches**
- The refusal is in the invoker. Code that calls the enforcer directly still gets `ALLOW`.
- Repair: say "on the invoker path" in register row MRP-DEFAULT-ALLOW.

**INV-3 | INFO | `invoker.py:1063-1068` | The protection depends on the tool's own declaration**
- A tool with `side_effects=False` leaves this check early. A tool that declares this wrongly is not refused here.

**INV-4 | INFO | `declarative_enforcer.py:30-33` | A wildcard `ALLOW` rule satisfies the new check**
- A rule with resource id `*` counts as applicable to every tool. This is an explicit host policy, not a default.

**INV-5 | INFO | `invoker.py:2408-2454` and `2555-2728` | A redrive without a dependency boundary is authorized once**
- It relies on the authorization in the preparation step just before. With a boundary, line 2473 authorizes again. I found no unauthorized path.

## 4. Answers to the six questions

**1. Kafka `enqueue` after a failure**

| Path | Result after the task failed |
|---|---|
| File watcher, same change token | It does not retry by itself, and did not before. If it sees the same file version again, nothing is published and it reports `enqueued`. Silent at the watcher, visible only in the task status (AA-2). |
| Manual ingest without a change token | A repeat never runs again, also when the content changed. The record states it. The enqueue answer does not show it. |
| Proof route | The payload carries a timestamp, so a repeated run id is refused. The route returns HTTP 502. Reported. |
| Connected-source repair and knowledge intake | They would lose the work silently on Kafka. The product wires the document-store queue, so they are not affected today (AA-4). |
| Vendor sync scheduler | Same. It would be refused on Kafka, which the product does not wire there (AA-8). |
| Lost-handle repair | A repeat of an unsettled task still publishes. A settled task returns its handle. |

- **Two first enqueuers, same submission:** both publish. The worker's admission handles the duplicate.
- **Two first enqueuers, different submissions:** the loser gets `ValueError`.
- **Repeat against a finishing worker:** the status can be reset (AA-1).
- **Crash after the digest and before the publish:** repeating the same submission heals it. Another payload stays refused (AA-5). If nobody repeats, the task is not published. It may show `PENDING` or have no status at all.

**2. Worker coverage**
- Not through the repaired composition. The argument must be named, production refuses `None`, and lab mode needs an explicit `None`.
- Two ways remain, and the record states both. A host can import the original composition from `agent_runtime_context`. A constructor can name `tenant_coverage` and ignore it.
- The Local Workspace factory uses the original composition and then replaces the sweep with a restricted one. I found no escape there.

**3. Dashboard**
- No path except `/health` is readable without a verified tenant. `/health` returns only a status and the host id.
- A caller of another tenant can read a snapshot built once at host start. It contains:
  - the host id;
  - governance flags, the policy denial rate and the count of prompts waiting for approval;
  - the critic pass rate, shadow coverage, the count of open human reviews and the budget use ratio;
  - anomaly and recommendation counts, and architecture scores;
  - total and open problem counts of the host tenant.
- It contains no task ids, tenant ids, names, problem texts or business content.
- This caller exists only when an identity provider issues tokens of several tenants. An API key has one configured tenant. Severity: LOW.
- The checkpoint routes use the resolved tenant to limit what is read. `host_tenant_gate.py` refuses a tenant that is not the host tenant. The dashboard does neither.

**4. Decision store opening**

| Case | Behaviour |
|---|---|
| Schema is `public` | No check. Opens. |
| `public` table missing | No warning. Opens. |
| `public` table unreadable | One warning. Opens. |
| Rows present | Raises `PostgreSQLUnreadPublicRowsError`. |
| Rows present, acknowledged | Opens with a warning. |

The check runs at every opening. I found only test and qualification callers. All call the opener directly, so the new argument can be passed where needed.

**5. MongoDB keyset filter**

The filter agrees with MongoDB's comparison rules, where null and a missing field sort together and first.

| Sort | Last value | Next rows |
|---|---|---|
| Ascending | value | `$gt` value |
| Ascending | null or missing | `$ne: null` |
| Descending | value | `$lt` value, or null or missing |
| Descending | null or missing | no further clause, only ties |

- **Prior field null:** the prefix uses equality with null. MongoDB matches null and missing fields with it, which is the same group the sort uses. This is correct.
- **Tie clause:** all sort fields equal and `row_key` greater than the last one. This is correct, also when a prior field is null.
- **Mixed directions:** each field uses its own direction. This is correct.
- **Limits:** different non-null types in one field are not fully paged, as the record states. Arrays are not covered.

**6. Invoker: is the default really deny?**

Yes for a tool that declares side effects, in every branch. No for a tool that declares none.

| Branch, side-effecting tool | Result |
|---|---|
| No enforcer | Refused |
| Policy not in enforcing mode | Refused |
| A rule denies or requires a human | Blocked; a human approval must satisfy it |
| No port, production | Refused |
| No port, not production, no applicable rule | Refused |
| No port, not production, `ALLOW` rule matches | Allowed by explicit policy |
| Port present | The port decides; an invalid answer is refused |

A tool with `side_effects=False` and no rule runs outside production. In production the execution guard and the runtime governance must be configured.

## 5. Earlier findings

| Finding | State | Reason |
|---|---|---|
| Y-1 | CLOSED | `FIXY_RECORD.md:69` now states null first ascending and last descending. |
| Y-2 | CLOSED | `FIXY_RECORD.md:19` now says a walk may repeat or miss rows and must be restarted. |
| Y-4 | CLOSED | The `query` docstring in `contracts/document_store.py` states the tie rule. |
| Z-1 | CLOSED | The warning names the risk and the remedy, and a test checks it. AB-3 is a small remainder. |

## 6. What I did not check

- No test run. The pass and fail counts in the records are not confirmed.
- No live Kafka, PostgreSQL, MongoDB or key-value store.
- Not every test that passes `artifact_store`. Those I read name the new argument.
- The full notes of the two register rows.
- Whether any deployed host uses an identity provider with several tenants.
- Code outside the three diffs, beyond the callers and helpers named above.

