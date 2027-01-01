# ECS-S5-42-DSQ: PostgreSQL document store query reads only what it asks for

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`. Sets no qualification status.

## What was wrong

`PostgreSQLDocumentStore.query` selected and parsed the whole partition, then applied prefix, bound, cursor and limit (`ECS-S5-34/WL7_GROWTH_DIAGNOSIS.md`, C5). Each causal evidence append asks a `limit=1` question twice, so worker memory and latency grew with the finished tasks of a tenant.

## What changed

- Partition, `row_key_prefix` and `row_key_upper_bound` are always in SQL, as bound parameters, compared with `COLLATE "C"` (code point order on UTF-8, as Python compares `str`). The prefix is a range `[prefix, next)`, so `%`, `_` and backslash are literal.
- Without equalities and sort, the cursor position, `ORDER BY row_key COLLATE "C"` and `LIMIT limit + 1` are in SQL too.
- With equalities or a sort, the key range is read and `query_documents_with_data_filters` filters and sorts as before.
- The cursor v1/v2 choice and the page build are shared with `DynamoDBDocumentStore` (`keyset_after_row_key`, `keyset_page`). Cursor bytes are unchanged: parity compares them with `InMemoryDocumentStore` under the same key.
- `last_query_rows_examined` of the PostgreSQL store changed value on the keyset path: it is now the rows parsed (at most `limit + 1`), before it was every row of the key range. With equalities or a sort it is unchanged. Its readers are tests that run on the in-memory store; none changed.

## Index

Added: `(partition_key, row_key COLLATE "C")`, created only together with a new table. PostgreSQL 16.6, database collation `en_US.utf8`, one partition, about 700 byte payloads, `EXPLAIN (ANALYZE, BUFFERS)`, median of 5:

| Rows | Query | Without index | With index |
|---|---|---|---|
| 10000 | prefix, `limit=1` | 2.34 ms, 1000 buffers (seq scan, sort) | 0.04 ms, 3 buffers |
| 10000 | middle page of 100 | 3.81 ms, 1000 buffers | 0.21 ms, 104 buffers |
| 100000 | prefix, `limit=1` | 17.68 ms, 10116 buffers | 0.03 ms, 4 buffers |
| 100000 | middle page of 100 | 23.99 ms, 10116 buffers | 0.18 ms, 105 buffers |

Index size: 0.7 MB at 10000 rows, 6.6 MB at 100000 (table 78 MB, primary key 8.7 MB). Cost not measured separately: one more index to maintain on every write.

An existing table is not touched at process start. For an existing installation, once per schema, outside a transaction:

```sql
CREATE INDEX CONCURRENTLY IF NOT EXISTS intergrax_document_records_row_key_c
    ON "<schema>".intergrax_document_records (partition_key, row_key COLLATE "C");
```

A failed concurrent build leaves an invalid index: drop it and run the statement again. Queries are correct without the index; without it the server still scans the partition, only the client no longer loads it.

## Other providers (`intergrax/integrations/providers/document_store/`)

| Provider | Found | State |
|---|---|---|
| Cassandra | Keyset read with `LIMIT` (`cassandra/client.py:205-258`); equalities and sort refused. No whole-partition load. Separate observation: the prefix end is `prefix + "\uffff"` (line 217), so a key whose next character is beyond the BMP is left out | open (not this defect) |
| DynamoDB | Keyset page already (`_shared/p2/clients.py`, `DynamoDBDocumentStore.query`); equalities and sort read the whole key range by design | unchanged behaviour |
| MongoDB | Filter, sort and limit go to the server (`mongodb/client.py:185-230`) | none |
| In-memory | Every query walks all rows of all partitions (`_shared/in_memory_document_store.py:106`); the rows are already in memory and nothing is parsed | open, for tests and local use |

## Tests

New: `tests/unit/integrations/providers/document_store/test_postgresql_query_pushdown.py` (4, the store's SQL on SQLite), `tests/integration/integrations/providers/document_store/test_postgresql_document_store_query_live.py` (6, PostgreSQL 16.6, each test with and without the index), shared cases in `testing_support/document_store_query_parity.py`.

| Run | Result |
|---|---|
| Unchanged code, first version of the unit tests and live tests | 4 failed, 2 passed. Three parse-count tests failed as intended. The parity test failed on a wrong case of its own: a sort with ties and no `$row_key` field, whose order no store defines (see Limits). That case was replaced by a sort that ends in `$row_key` |
| Unchanged code, corrected cases | 3 failed (parse count), 3 passed (parity twice, live paging: they guard the meaning, which the old code also met) |
| Changed code, new tests | 10 passed |
| Changed code, 25 unit files that name the store, the helper or the causal evidence store, plus the new tests | 375 passed, 0 skipped |

Not run here: the physical DIST-SCALE-X tests that use this store.

## Measurement

Probe `.tmp/session/dsq/probe2.py` (the C5 probe, copied; it also times `append`): one process enqueues and drains one task per slot, 3 tenants, own schema dropped at the end, 300 warm-up slots, up to 2500 slots or 900 s. One run each, not in parallel.

| | Before | After |
|---|---|---|
| Slots run | 2346 (time limit) | 2500 |
| Working set, start to end | 183.8 to 198.9 MiB | 182.6 to 183.9 MiB |
| Working set per slot | 6.59 KiB | 0.53 KiB (0.17 fitted on the second half) |
| Causal evidence `append`, first tenth to last tenth (mean) | 139.8 to 336.7 ms | 73.0 to 76.5 ms |
| Causal partition read, early to late | 24-27 to 124-132 ms | 5 ms, flat |
| Time per slot (mean) | 384 ms | 273 ms |

Partitions reached about 6500 rows each (6168 before). The absolute times include the client's round trips on this host.

## Limits

- The database is assumed to be UTF-8; under another encoding collation `"C"` does not give code point order.
- A prefix or bound holding a lone surrogate now raises in the driver; before it matched as a Python string. No stored key can hold one.
- A sort with ties and no `$row_key` field has no defined order among the ties, and a cursor skips the rest of a tie. This is in the shared helper, unchanged and open.
- A query with equalities or a sort still loads its whole key range.
- The probe is a short run on a shared host. No WL-7 run.
