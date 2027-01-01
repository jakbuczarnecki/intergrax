# ECS-S5-42-FYZV independent delta check of FIXY and FIXZ

Revision read: worktree `D:\Projekty\_wt\intergrax\ec-integration`, `5f0fbc0e4b720bc370bce9bd310f758f5e4102f2`. This is the newest entry in the worktree's HEAD log, read from the file and not through git.

AI session, not an external audit.

Method: I read the code, tests and records. I ran nothing, so every test count in the records is the producer's claim. Paths below are relative to the worktree. `REC/` stands for `docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-42/`.

## Verdicts

| Repair | Verdict |
|---|---|
| FIXY | ACCEPTED WITH FINDINGS (2 LOW, 2 INFO) |
| FIXZ | ACCEPTED WITH FINDINGS (1 LOW, 2 INFO) |

No HIGH or MEDIUM findings. None of the findings is a reason to revert.

## FIXY: what the code shows

**Tied sort pages**
- In-memory, DynamoDB and PostgreSQL share one helper, `intergrax/integrations/_shared/document_store_query_support.py:58-114`. It orders by the sort fields, then by ascending `row_key`. The cursor test uses the same order, so each tied row comes back exactly once. This holds for asc, desc and several sort fields.
- MongoDB appends `row_key` ascending to the server sort (`mongodb/client.py:184-190`). Its keyset filter adds the matching tie clause (`document_store_query_support.py:158-161`). The loop past expired rows passes the last row key too.
- With `$row_key` already in the sort there are no ties, and neither addition applies.
- The cursor format is unchanged, so old cursors decode. See Y-2 for what such a walk returns.
- Null or missing sort values on MongoDB are left out here, as instructed.

**Prefix end**
- `prefix_end` (lines 36-44) is right at U+D7FF (it goes to U+E000), at a trailing U+10FFFF, and for a prefix of only U+10FFFF (no successor).
- Cassandra (`cassandra/client.py:207-259`) picks the tighter of the prefix end (exclusive) and the upper bound (inclusive), also with an after-key. PostgreSQL (`postgresql/client.py:162-197`) ANDs all conditions. I found no wrong combination.

**Callers:** I found no missed caller of the changed helper signatures.

## FIXZ: status of the earlier findings

| Id | Status by reading | Note |
|---|---|---|
| W-1 | Closed in code | Residual in Z-1; the catalog query is not proven on a live server, as the record says |
| W-2 | Closed | Blank or padded tenant ids are refused. LKW strips its values first (`host/artifact_retention.py:156`) |
| W-3 | Closed | The test drives the real consumer and `start()`. The record says there was no red run |
| W-4 | Closed | |
| W-5 | Closed for the limit case | Rows that become due after the start are still not reported, as stated |
| X-1 | Closed | The version constant is exported and pinned by a test |

- **Hidden failures:** the RabbitMQ worker tests for permanent errors before transient ones, so I found no permanent error that is now retried silently.
- **Messages:** FIXZ does not touch the settle logic, so it adds no loss or duplication there.
- **Tenant boundary:** `TenantCoverage.admits` is unchanged.

## Findings

**Y-1 | LOW | `REC/FIXY_RECORD.md:69`, against `document_store_query_support.py:69-74` | The record states the null order backwards.**
- It says the shared helper orders null last in ascending order. The code orders null first in ascending and last in descending, which is the order the record gives for a MongoDB server.
- Scenario: the agent repairing the null defect follows the record and flips one side to "align" them.
- Consequence: a real order mismatch between stores that does not exist today. Correct the record and tell the running repair.

**Y-2 | LOW | `REC/FIXY_RECORD.md:19`, `tests/unit/integrations/providers/document_store/test_sort_ties.py:96-113` | An old cursor can also miss rows, not only repeat them.**
- Scenario, with the test's own data: rows were inserted as e, b, d, a, f, c, all tied, and read with limit 1. The old code returned `b` first. After the upgrade the cursor resumes with c, d, e, f, so `a` is never returned.
- The test asserts exactly `cdef` and does not name the loss. The record says only "may repeat rows".
- Consequence: a caller that carries a cursor over the upgrade can lose a row silently. This is not a regression, because the old code skipped the whole rest of the tie. The record should say "may repeat or miss rows; restart the walk".

**Z-1 | LOW | `intergrax/runtime/long_running/postgresql_task_checkpoint_store.py:163-169` | The warning for unreadable `public` tables does not name the risk.**
- Scenario: checkpoint rows landed in `public`, then the role lost `USAGE` or `SELECT` there. The store opens with one warning and no acknowledgement. Readable rows in the same place refuse to open.
- Consequence: a terminal record in `public` stays unseen, so a finished task can run again. For a role without `USAGE`, the old name lookup was expected to raise, so this case now fails open.
- The record states the warning as a decision (`REC/FIXZ_RECORD.md:18`), which I accept. The message says only "rows there are not checked"; it should name the possible re-run and the remedy.

**Y-3 | INFO | `tests/unit/integrations/providers/document_store/test_cassandra.py:395-420` | Untested combination.**
- The new prefix cases do not combine a prefix without a successor, or one at the surrogate gap, with an upper bound.
- Scenario: a later edit picks the lower-bound-only statement although a bound was given. Rows above the bound are returned and these cases still pass. The code is correct today.

**Y-4 | INFO | `intergrax/integrations/contracts/document_store.py:410-422` | The tie rule is missing from the public contract.**
- The `query` docstring promises only "deterministic bounded pages".
- Scenario: a third-party store skips the rest of a tie, as the bundled ones did, and its author finds no text it breaks.

**Z-2 | INFO | `postgresql_task_checkpoint_store.py:173` | Row-level security is not covered.**
- Scenario: the role has `SELECT`, but a row policy hides the leftover rows. The probe finds none, and the store opens with neither warning nor refusal. This rests on general PostgreSQL behaviour and was not tested.

**Z-3 | INFO | `intergrax/runtime/long_running/scheduler.py:152-179` | False "incomplete" warning at the exact limit.**
- Scenario: exactly 1000 rows are due and all were checked. The log still says the check was incomplete. Harmless noise.

## Do the tests prove the behaviour?

- **`test_sort_ties.py`: yes** for in-memory, the MongoDB fake and the DynamoDB fake. The MongoDB fake reverses its rows, so a missing tie key shows.
- **PostgreSQL ties: indirectly.** They are compared with the in-memory store, with SQL run on SQLite. A defect in the shared helper would pass that comparison alone; `test_sort_ties.py` covers the helper.
- **W-1: partly.** The fake encodes the assumed server answers, so the tests prove the reaction to them, not the catalog query itself.
- **W-2, W-3, W-5 and X-1:** by reading, the tests would fail with the defect present.

## Tenant, security, data and contract effects

- **Tenant isolation:** I found no cross-tenant read or write. The MongoDB `$or` stays beside the `partition_key` condition.
- **Security:** I found no secrets in the changes.
- **Data loss:** no stored data is lost. Y-2 and Z-1 are the two cases where existing rows can go unseen.
- **Contract:** the new tie order, the extra Cassandra keys, the PostgreSQL warning and the scheduler warning are stated in the records. The missed-row case in Y-2 is not.

## Not checked

- No test, linter, type check or live server was run. MongoDB index use and sort cost with the extra key are also unmeasured.
- The pika sources. This worktree has no `.venv` copy, so how pika surfaces DNS and authentication errors is not confirmed.
- The second half of `test_mongodb.py` and the rest of `test_rabbitmq_worker.py` after line 275.
- The full delivery specification, and the intermittent diagnostics failure in the FIXY record.
- The two repairs still being edited in other worktrees.

DONE: verdict delivered
