# ECS-S5-34-TLX: independent verdict on the bounded-fetch cancel fix

This record changes no disposition, requirement or qualification status and grants no qualification `PASS`. The verdicts below judge the product fix only.

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34 (sub-item ECS-S5-34-TLX).

## Object

PR 1663, branch `ecs-s5-34-tlx-cancel`, head `d44c31e606f57d4c62b0b577c7a5778ad963f1bb` (checked after `git fetch` and `git switch -C verify-tlx-cancel FETCH_HEAD`). Reviewed: `TOOL_LIFE_X_CANCEL_DEFECT_RECORD.md`, the diff of `intergrax/integrations/providers/relational_store/postgresql/adapter.py` and of `tests/unit/integrations/providers/relational_store/test_postgresql_bounded_fetch.py`.

## Independence and its limits

The verifier is a separate agent session that did not write the fix and did not read the author's session. Limits: same model family and the same repository rules as the author; the verifier saw the defect record before reading the code; no physical PostgreSQL was used (not permitted), so the real-server behaviour of cancel (idle backend ignores a cancel; a cancelled statement aborts the transaction) is taken from PostgreSQL documentation and the author's physical runs, not re-observed. The author's physical runs (20 single, 19-test file) were not repeated or audited; only their stated platform was checked.

## Verdict: PASS (product fix), with 1 medium-low and 3 informational findings

| # | Point | Result |
| --- | --- | --- |
| 1 | Cause | PASS (mechanism shown; sole-cause claim not proven, see F5) |
| 2 | Fix under concurrency | PASS for one fetch at a time; FAIL for two concurrent fetches on one store (F1) |
| 3 | Transactions | PASS |
| 4 | Other users of cancel / bounded fetch | PASS |
| 5 | Tests are real | PASS |
| 6 | Record claims and limits | PASS |

### 1. Cause

Old code: `cancel_backend` is only `conn.cancel()`, with `itersize = 1` so every row is one `FETCH`. PostgreSQL ignores a cancel signal when the backend runs no statement, so a cancel between two `FETCH` statements has nothing to hit and the old code keeps no memory of it. The conclusion is supported as a mechanism: the server-free test (fake `cancel()` that only records, hook between rows) shows the old code cannot retain a cancel, and 5 reds on the old adapter were reproduced (point 5). Limit: the fake encodes the server semantics as an assumption, and no pre-fix physical reproduction exists in the record (it says so); the 2-of-4 failures are coordinator-reported. The mechanism is sufficient to explain them, not proven to be the only cause (F5).

### 2. Fix under concurrency

Read of the code plus probes (`.tmp/verify/probe_tlx.py`, throwaway, not committed), fakes as in the unit test:

| Case | Result |
| --- | --- |
| cancel before fetch starts | not flagged (`active` false), later fetch unaffected (unit test, kept) |
| between BEGIN and first FETCH (DECLARE only runs) | flagged; fetch ends `QueryCanceled` after the first row or at the end (probe P4) |
| during a FETCH | server cancel raises `QueryCanceled` in the stream; flag also set, real exception wins |
| between FETCHes | flag checked per row, raises (unit test, kept) |
| after last row | `_end_bounded_fetch` under lock sees the flag, raises (unit test) |
| empty result, cancel after DECLARE | raises (probe P5) |
| during cursor close | raises (probe P6) |
| after the end | `active` false, flag not set (unit test) |
| deadlock: `conn.cancel()` held under the lock | the lock is held only by `cancel_backend` and the two short begin/end sections. A blocked `cancel()` delays fetch end, then both finish (probe P7, no deadlock). The fetch thread never holds the lock while calling the connection. |

Active flag on exception paths: `classify_...` runs before `_begin_bounded_fetch`, so a raise there never sets the flag (probe P3). After `_begin_bounded_fetch` the only statements outside the `try` are `uuid.uuid4()` and two assignments; everything else (BEGIN, cursor creation, execute) is inside, and the `finally` always calls `_end_bounded_fetch` (probes P1, P2: flag false). Only an asynchronous exception (for example `KeyboardInterrupt` exactly there) or a `uuid4` `OSError` could leave `active` true; consequence is limited, the next fetch start clears it, and a cancel in between only sets a flag that is cleared (F3).

Concurrent fetches on one store: not prevented. The API allows two threads to call `fetch_query_bounded` on one store (psycopg serializes statements on the connection, a named cursor inside an open transaction is allowed). The state is one boolean, not a count: when fetch A ends it sets `active` false and clears the flag while fetch B still runs, and fetch B start clears a pending flag of A. Probe P8: B mid-stream, A finishes, then `cancel_backend`: B is not cancelled (cancel lost) (F1).

### 3. Transactions

Adapter-owned `READ ONLY` transaction: rolled back on any error including the synthetic cancel; connection reusable (unit test). Caller-owned: neither commit nor rollback, consistent with the existing contract. Relation to real server behaviour: a server-side cancel that hits a running statement aborts the current transaction (`INERROR`), so a caller must roll back anyway; a synthetic cancel (flag only, nothing ran at the server) leaves the caller transaction healthy. Both end with `QueryCanceled` at the caller and the adapter does not mutate caller state in either case; the difference is not a defect, but callers must not assume the transaction state after a cancel (F2).

### 4. Other users

`grep` over `intergrax`, `agents`, `applications`: `cancel_backend` is called only by tests (the unit file and the physical `test_tool_life_x_l3_physical_postgresql_qualification.py`); `fetch_query_bounded` is called by `relational_store_execution_adapter.py` and implemented by the SQLite adapter (no cancel). No code catches `QueryCanceled`. Without a cancel the new code path only adds a lock and a flag check per row; results, truncation, commit and rollback on the non-cancel path are unchanged (the existing 19 unit tests pass unchanged). The diff also reorders imports and reformats one line (`ruff format`); no behaviour effect.

### 5. Tests

Commands (worktree of this verifier, `verify-tlx-cancel` at the head):

- `uv run --extra integrations-postgresql pytest tests/unit/integrations/providers/relational_store/test_postgresql_bounded_fetch.py -q`, head: exit 0, `26 passed`. (Without `--extra integrations-postgresql` the file fails at import of `psycopg`, exit 4; environment, not a defect.)
- Same command with `adapter.py` temporarily replaced by `git show origin/development:<path>`: exit 1, `5 failed, 21 passed`, the five `DID NOT RAISE QueryCanceled`: `test_cancel_between_fetches_...`, `..._in_adapter_owned_transaction_...`, `..._in_caller_owned_transaction_...`, `..._after_last_row_before_return_...`, `..._when_row_limit_stops_the_stream_early_...`. This matches the record (the 2 passing negative tests hold before and after). The adapter was restored with `git checkout HEAD -- <path>`; `git status` clean, HEAD unchanged.
- `uv run --extra integrations-postgresql python .tmp/verify/probe_tlx.py`: exit 0; results P1 to P8 above.

Uncovered by the author's tests and covered by my probes: cancel at the first FETCH, empty stream, cancel during close, exception before the try, deadlock with a blocked `cancel()`, concurrent fetches. Only the last one fails (F1). The unit tests use single-threaded hooks; there is no real threaded cancel test, which is an acceptable limit for a server-free file.

### 6. Record claims and limits

Every checked claim is true: the 5 reds and 21 passes, 26 passed with the fix, commit contents, same-pattern statement (SQLite has no cancel), transaction behaviour, the residual signal limit. The record states native PostgreSQL 17.6 on Windows, outside the locked Docker 16.6 profile and "not evidence for that profile", states that the 2-of-4 rate is coordinator-reported and not re-measured, and that no pre-fix physical reproduction exists. The record does not mention the concurrent-fetch limit (F1). Physical run figures and SHA-256 prefixes were not verifiable here (logs not committed).

## Findings

| ID | Severity | Finding | Smallest repair |
| --- | --- | --- | --- |
| F1 | Medium-low | Two concurrent `fetch_query_bounded` calls on one store share one boolean: the first to end clears `active` and the flag, so a cancel for the other is lost (probe P8). No in-repo caller cancels at all today, so no current exposure. | Replace the boolean by a counter (`_active_fetches`) and a per-fetch token, or document and assert single-fetch-per-store. Add the probe as a test. Alternatively state the limit in the record. |
| F2 | Info | After a flag-only cancel in a caller-owned transaction the transaction stays healthy; after a server cancel it is aborted. | State in the record or docstring that the caller must not assume the transaction state after `QueryCanceled`. |
| F3 | Info | `uuid.uuid4()` and assignments sit between `_begin_bounded_fetch` and `try`; an asynchronous exception there leaves `active` true until the next fetch start. | Move `_begin_bounded_fetch()` inside the `try` (the `finally` already ends it), or call it right before `try`. |
| F4 | Info | `_raise_if_cancel_requested` reads the flag without the lock (safe under the GIL for a bool), and a flag set during a long first FETCH is seen only after that FETCH returns: latency, not loss. | None required. |
| F5 | Info | Sole-cause claim for the physical 2-of-4 failures rests on a fake and 20 plus 19 post-fix runs; no pre-fix physical failure was re-observed. | Optional: one pre-fix physical series on the next qualification pass. Not a blocker for this fix. |

No producer file was changed by this verification. Verifier files: this record only; throwaway probe under `.tmp/verify/` (not committed).
