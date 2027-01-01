# Delta review ECS-S5-42-FWXV: packages FIXW and FIXX

This is a read-only AI session review. It is not an external audit, not a G6 pass and not the C4 review record.

- **Reviewed state:** worktree `D:\Projekty\_wt\intergrax\ec-integration`. Its branch ref holds `738919d2be600cd283d059cf9716811f87e4a125`. I could not check for uncommitted changes. Paths below are relative to this root.
- **Checks run:** none. I ran no tests, linters, builds, brokers or databases. "Would fail on the old code" is my conclusion from reading the diff. Test counts in the two records are the authors' claims.

## Verdicts

| Package | Verdict |
|---|---|
| FIXW | ACCEPTED WITH FINDINGS (no HIGH or MEDIUM) |
| FIXX | ACCEPTED WITH FINDINGS (no HIGH or MEDIUM) |

A-3 and B F1, F2, F4 and F5 are not addressed by either package. These verdicts do not close them.

## Status of the audit findings

### Audit A

| Finding | Status | Evidence | Test |
|---|---|---|---|
| A-1 padded tenant | REPAIRED at enqueue, with a residual | `intergrax/queueing/providers/broker_task_queue_base.py:69-74`, called at `kafka/kafka_task_queue.py:101` and `rabbitmq/rabbitmq_task_queue.py:65`. Worker: `rabbitmq/rabbitmq_worker.py:237-250, 320-325` | `tests/unit/queueing/test_broker_enqueue_tenant.py`, `test_rabbitmq_worker_settlement.py`, `test_rabbitmq_worker.py:218`. The enqueue tests would fail on the old code. The record admits that the two cases in the last file were written after the change, with no observed red run. |
| A-2 unread `public` rows | REPAIRED | `intergrax/runtime/long_running/postgresql_task_checkpoint_store.py:72, 146-172`: four tables, every construction, refusal before any DDL | `tests/unit/runtime/long_running/test_postgresql_checkpoint_schema.py`. Would fail on the old code. It uses a fake database, not PostgreSQL. |
| A-3 rollback text | NOT ADDRESSED | The FIXW record places the reopen draft outside the package | None |
| A-4 DNS failure | REPAIRED in the classifier | `rabbitmq_worker.py:48-63` | `test_rabbitmq_worker.py:269`. Would fail on the old code, but see W-3. |
| A-5 coverage without host | REPAIRED | `intergrax/queueing/providers/tenant_coverage.py:35-36` | `test_kafka_worker_tenant_coverage.py:141`. Would fail on the old code. |
| A-6 shared queue | PARTLY | Docstrings in `rabbitmq/bundle.py` and `rabbitmq_worker.py:101-102`. The migration text the audit also asked for is not in the package. | None (documentation) |
| A-7 padded sweep ids | REPAIRED | `intergrax/runtime/task/worker_bootstrap.py:167-170` | `test_worker_bootstrap_sweep_coverage.py`. Would fail on the old code. |
| A-8 foreign due rows | PARTLY | `intergrax/runtime/long_running/scheduler.py:149-173`. The code part is done; the migration text of audit section 6.10 is not in the package. | `test_scheduler_host_tenant.py`. Would fail on the old code. |

### Audit B

| Finding | Status | Evidence |
|---|---|---|
| F1 Kafka migration and rollback | NOT ADDRESSED | The README diff changes only the F3 sentence |
| F2 reopen draft | NOT ADDRESSED | No change in the diffs |
| F3 wrong outcome in README | REPAIRED | README line 449 and the dated correction in `FIXM_RECORD.md`. Documentation, no test. |
| F4 Slack check while disabled | NOT ADDRESSED | No change in the diffs |
| F5 constructor protocol announcement | NOT ADDRESSED | No change in the diffs |

### Audit C

| Finding | Status | Evidence | Test |
|---|---|---|---|
| F1 `bind_run` marker | REPAIRED | `intergrax/agents/persistence/declarative_run_binding.py:14-16` | Pins the constant only. Would fail on the old code. |
| F2 cancel and deadline keep the key | REPAIRED | `intergrax/runtime/nexus/tools/invoker.py:205-211, 556-563`; flag set at 1580, 1596, 1601, 1614, 1628, 1699 | `test_ecs_s5_42_tsg_claim_release.py:373-432`: 16 release cases and 6 not-released cases. The release cases would fail on the old code. |
| F3 LLM hook subject | REPAIRED | `intergrax/runtime/hooks/llm_hooks.py:48-49` | `test_llm_hooks_tenant_scope.py`. Would fail on the old code. |
| F4 legal extras | REPAIRED | `applications/legal_application/docs/BUILD_AND_DEPLOY.md:49` matches `applications/legal_application/pyproject.toml:12` | None (documentation) |

## New findings

### FIXW

**W-1 | LOW | `intergrax/runtime/long_running/postgresql_task_checkpoint_store.py:154-159` | The `public` check can fail, or skip a table silently**
- **Scenario 1:** a hardened database has revoked `USAGE` on schema `public` from the application role. From my knowledge of PostgreSQL, not tested, `to_regclass('public.task_checkpoints')` then raises a permission error instead of returning NULL. Every construction fails with a raw database error, and the acknowledge flag does not help because the check runs first.
- **Scenario 2:** the role has `USAGE` but no `SELECT` on `public.task_execution_terminal`. The table is skipped without a log line, so a terminal record left there stays unnoticed and a finished task can run again. The record states this limit; the running system does not.
- **Repair:** check `has_schema_privilege('public', 'USAGE')` first. Log one warning naming each table that exists but cannot be read. Confirm on a real PostgreSQL.

**W-2 | LOW | `intergrax/queueing/providers/tenant_coverage.py:34-38` | Coverage still accepts a blank or padded tenant id**
- **Scenario:** a composition passes `host_tenant_id="acme "` and `tenant_ids={"acme "}`. The RabbitMQ worker compares `envelope.tenant_id.strip()` (`rabbitmq_worker.py:237`), so every message of `acme` is refused and acknowledged. The refusals are kept under `"acme "`, but the tasks do not run. This is the same configuration fault that A-7 now rejects for sweep ids.
- **Repair:** reject blank or padded ids in `__post_init__`, with a test.

**W-3 | LOW | `tests/unit/queueing/rabbitmq/test_rabbitmq_worker.py:269-271` | The A-4 test does not cover the path the audit named**
- The audit asked for a test that raises `socket.gaierror` from the connection factory. The test calls `_is_transient_poll_error` directly.
- **Scenario:** a later change to the wrapping in `rabbitmq_channel.py:70-73` or to the loop at `rabbitmq_worker.py:180-190` ends the worker on a DNS failure, and this test still passes.
- **Repair:** add one case that lets the reopen raise `gaierror` and asserts that `start()` polls again.

**W-4 | INFO | `rabbitmq_worker.py:56, 62` | Name resolution is tested before the permanent errors**
- **Scenario:** a permanent error raised while a `gaierror` was being handled counts as transient, and the worker polls forever with warnings only. A wrong host name at start still fails at once, because the channel slot opens in its constructor (`rabbitmq_channel.py:58`).
- **Repair:** follow `__context__` only when `__suppress_context__` is false, and test the permanent classes first.

**W-5 | INFO | `scheduler.py:156-173` | The report can miss foreign rows**
- **Scenario:** the 1000 oldest due rows all belong to the host and foreign rows follow. The count is 0 and nothing is logged, although the limit was reached. Foreign rows that become due after the start are never reported by that instance.
- **Repair:** when the limit is reached with a count of 0, log that the check was incomplete.

**W-6 | INFO | `intergrax/queueing/providers/kafka/kafka_worker.py:177-181` | Residual of A-1**
- **Scenario:** a padded message published before the upgrade is logged and committed, and its status stays PENDING. The record states this limit.
- **Repair:** state it in the migration text.

### FIXX

**X-1 | LOW | `intergrax/contracts/governance_audit_read.py:26-36` | New public contract without a version marker**
- The specification requires an explicit version for a new or evolved public contract. `GovernanceAuditEventSource` is exported and has none.
- **Scenario:** a third-party sink that has only `events` is passed to `InMemoryGovernanceAuditReadAdapter` and fails at its first read with `AttributeError`. No version announces the new `dropped_event_count` member.
- **Repair:** add a version constant as done for `bind_run`, or record why this protocol is exempt.

**X-2 | INFO | `intergrax/runtime/agent_governance/audit_read.py:56` | One tenant can block audit reads of all tenants**
- **Scenario:** one tenant fills a shared sink, the sink drops an event, and every later read by any tenant is refused for the life of the sink. This is fail-closed and affects availability only. The record states it, and I found the adapter used only in tests.
- **Repair:** none needed now. A production reader needs a sink that does not drop.

**X-3 | INFO | `PUBLICATION/INDEPENDENT_AUDIT_C.md`, migration text M6 | Text is out of date**
- The sentence that cancel and deadline before submit still complete the key is no longer true. The FIXX record says so and leaves the file unedited.
- **Repair:** use the corrected sentence when the migration text is published.

## Answers to the specific questions

- **Can a call whose effect may have started release its key?** I found no such path.
  - `admitted_or_submitted` is set before the durable admission write (`invoker.py:2243-2248`) and before the worker submit (`2359-2364`). It is never reset within an invocation, so a later cancel or deadline cannot release after an earlier attempt.
  - Both places that raise the parent-deadline error (`2411`, `2471`) come before admission and submit.
  - The in-memory and SQLite stores also refuse to abandon a claim with a durable admission (`in_memory_idempotency_store.py:269`, `sqlite_idempotency_store.py:499`). I did not read the Redis script body.
  - After a release, the operation record is still not started and active, so a retry may start (`external_operation_ownership.py:93-125`).
  - The redrive path releases nothing.
- **Events and dropped count:** no race defect. Events are read first and the count second, and the count never falls. A drop in between can only cause an extra refusal.
- **Message loss or double execution:** I found no new case for correctly configured workers; W-2 is a configuration case. A RabbitMQ message that names a task is settled only after its outcome or refusal is stored. The Redis and SQLite stores accept a blank tenant id, so such a message ends FAILED and does not loop.
- **Tenant isolation:** I found no cross-tenant write. Refusals are stored under the host tenant. The scheduler report logs a count only, and its store filters trim the tenant in the same way as the scheduler.
- **Acknowledge flag:** it is off by default and only turns the refusal into a warning. No row is moved or removed. It has no environment setting, and decision checkpoints in `public` are not checked; the record states both.
- **Version markers:** present for `bind_run`, both quota models and the middleware subject facet. Missing as in X-1. Three behaviour changes are described only in the records: `ValueError` at enqueue, the stricter `TenantCoverage`, and the key release on cancel. They belong in the migration text.
- **Tier boundaries, language, secrets:** the diffs add no import from `agents` or `applications` into `intergrax`. The text is English, and I saw no secrets. Comments are accurate; the `TenantCoverage` docstring has one broken line wrap (`tenant_coverage.py:25-26`).

## Coverage

**Read in full:** both diffs (with both records inside them), the three audits, `rabbitmq_worker.py`, `rabbitmq_channel.py`, `rabbitmq_message_consumer.py`, `broker_worker_base.py`, `kafka_delivery.py`, `tenant_coverage.py`, `task_index.py`, the Redis and SQLite key-value stores, `audit.py`, `audit_read.py`, `idempotency_pre_effect_coordinator.py`.

**Read in part:** `invoker.py`, `scheduler.py`, `postgresql_task_checkpoint_store.py`, `kafka_worker.py`, `broker_task_queue_base.py`, `worker_bootstrap.py`, the external-operation modules, and search results for the idempotency stores.

**Not read or not verified:**
- The Redis idempotency script bodies and the dependency concurrency boundary implementation.
- pika itself. It was not found in the two checkouts I searched, so how it reports a DNS failure is unconfirmed.
- PostgreSQL permission behaviour, which W-1 takes from general knowledge.
- Most unchanged test files and the full text of the delivery specification.
- The Celery and document-store queues, beyond noting that they do not use the new enqueue check.
- The red and green test runs claimed in the records, including the FIXW dependent run that stopped at its 600 s limit.

DONE: reviewed 738919d2be600cd283d059cf9716811f87e4a125
