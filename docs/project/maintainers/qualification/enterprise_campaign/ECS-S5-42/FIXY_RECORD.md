# ECS-S5-42-FIXY: tied sort pages and the Cassandra prefix end

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`. Sets no qualification status. Both defects were listed as open in `DSQ_RECORD.md`.

## DSQ-SORT-TIES

Defect: a sort without `$row_key` had no defined order among tied rows, and the next page compared only the sort values, so the rest of a tie was skipped. Present in the shared helper (in-memory, DynamoDB, PostgreSQL stores) and, separately, in the MongoDB store (server-side sort and keyset filter). Cassandra refuses sort.

Fix: row_key, ascending, is the last sort key, in the order and after the cursor position.

- `_shared/document_store_query_support.py`: `sort_documents`, `document_after_sort_cursor` (new argument: the cursor row key).
- `mongodb/client.py`: `row_key` ascending is appended to the server sort, and `build_mongo_keyset_filter` (new argument: `last_row_key`) adds a clause for equal sort values and a greater row key. Neither applies when the sort already has `$row_key`.

Cursor format unchanged; a cursor issued before still decodes.

Behaviour changes for callers:

- Tied rows come in ascending row_key order, also under a descending sort, and every one of them is returned.
- A cursor issued before the change, inside a tie, resumes with the tied rows of a greater row key. The old order within a tie was not defined, so such a walk in flight may repeat or miss rows; restart the walk.
- The MongoDB server sort has one more key. Index use and sort cost on a real server were not measured.

Execution lineage (`runtime/execution/lineage/document_store_persistence.py:135`, not changed) sorts on one data path: `discovery_position`, `admission_position` or `root_execution_id`. The positions are handed out by one atomic batch per run or attempt that replaces the counter row only if it is unchanged, and a segment row is keyed by its root execution id, so under the current writer these values do not tie. The helper now covers a tie should stored data hold one.

## DSQ-CASSANDRA-PREFIX

Defect: the prefix end was `prefix + "\uffff"`, so a key whose next character is U+FFFF or above was left out.

Fix: `prefix_end` (code point successor, surrogates skipped) moved from the PostgreSQL client to the shared helper; both providers use it. A prefix of only U+10FFFF has no successor: the Cassandra store then reads with a lower bound alone (one new prepared statement). `git grep -n uffff -- intergrax` finds no other occurrence.

Behaviour change: a prefix query on Cassandra now returns those keys.

## Tests

New: `tests/unit/integrations/providers/document_store/test_sort_ties.py` (28 cases: in-memory, MongoDB fake that returns ties unordered, DynamoDB fake, old cursor), 4 prefix cases in `test_cassandra.py`, one tie-only sort in `testing_support/document_store_query_parity.py` (PostgreSQL SQL on SQLite against the in-memory store). Changed: the expected MongoDB keyset filter in `test_document_store_query_contract.py` has the tie clause.

Command, three files (`test_sort_ties.py`, `test_cassandra.py`, `test_postgresql_query_pushdown.py`): `.venv/Scripts/python.exe -m pytest -q -m "not network" <files>`.

| Run | Result |
|---|---|
| Unchanged product code, first version of the new tests | 32 failed, 41 passed (includes harness errors in the MongoDB and DynamoDB cases of the first version) |
| Changed code, first version | 18 failed, 55 passed: the MongoDB and DynamoDB cases built their store wrongly; test error, fixed |
| Corrected tests, product diff reverted | 29 failed, 44 passed |
| Changed code, `test_sort_ties.py` | 28 passed |
| Dependent files, one run, limit 1500 s | timeout at about 42%: no result |
| Four batches: 1, 3, 4 | 535 passed; 574 passed, 1 deselected; 587 passed |
| Batch 2, limit 1500 s | timeout: no result; rerun in parts |
| Parts 1 and 2 of batch 2 | 276 passed, 5 deselected; 265 passed |
| Part 3 of batch 2, limit 1500 s | stopped at its limit (the session also restarted): no result for the run; the tests without a result rerun in three runs |
| Part 3: 5 architecture files | 46 passed |
| Part 3: 3 background and 4 diagnostics files | 203 passed, 1 failed (below) |
| Part 3: `test_npsc5f_r2_final_journal_completeness_ordering.py`, without the case already passed, limit 3600 s | 32 passed, 1 deselected (2194 s) |
| Part 3: before it stopped | `test_npsc5f_r1_final_...tenant_integrity.py` 29 passed and the R2 implementation gate case passed; these two results stand |

Dependent run command: `python scripts/hooks/igx_bounded.py run --name fixy-dep --limit 1500 --dir <worktree>/.tmp/session/tasks -- <worktree>/.venv/Scripts/python.exe -m pytest -q -m "not network" <files>`, where the 191 files (the batches are `split -n l/4` of that list, the parts `split -n l/3` of batch 2) are the `tests/unit/**/test_*.py` found by `git grep -lE "document_store_query_support|query_documents_with_data_filters|DocumentDataSort|InMemoryDocumentStore|MongoCollectionClient|create_mongodb_document_store|DynamoDBDocumentStore|create_dynamodb_document_store|PostgreSQLDocumentStore|create_postgresql_document_store|CassandraCqlClient|create_cassandra_document_store|providers\.document_store|document_store_query_parity|cross_process_spine\.durable_document_store"`.

`ruff check` and `ruff format --check` on the touched files: clean. `pyright` on them: 29 errors (5 in `mongodb/client.py`, 1 in `cassandra/client.py`, 23 in `test_cassandra.py`), none on a changed line; no separate baseline run.

The one failure is `test_diag_enterprise_1_r3_maintenance_safety.py::test_health_h2_many_skips_then_clean_query_recovers`. It is intermittent: the file then passed 16 of 16 in two further runs on the changed code, and the same test failed in one of two admitted runs on a worktree at `c5ebb39363`, which does not have this change. The problem store it tests queries without sort, equalities or bound, a path this change does not alter. Not diagnosed further.

Each of the two `pytest` runs on `c5ebb39363` used an existing worktree of another task (`ec-d6-11-base`), reading only. One further attempt there was refused by pytest admission (10 of 10 runs active). The "product diff reverted" run above reversed the uncommitted product diff in this worktree and applied it again.

## Not run, not proven

- No live Cassandra, MongoDB, DynamoDB or PostgreSQL; the live PostgreSQL parity test (which now has the tie case) was not run.
- No whole-tier run.

## Found, not changed

- MongoDB sorted paging with a missing or null sort value: the keyset filter uses `$gt`/`$lt` against null, which a server matches to nothing, while both the server and the shared helper order null first ascending and last descending (corrected: the first text stated the helper order backwards). Rows can be skipped. The keyset filter is repaired in `FIXAB_RECORD.md`. Only the tie clause matches null correctly. No live server was used to confirm.
