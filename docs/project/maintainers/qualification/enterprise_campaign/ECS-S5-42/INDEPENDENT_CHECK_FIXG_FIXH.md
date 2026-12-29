# ECS-S5-42 independent check of FIXG and FIXH

Written by an AI agent that did not write either repair; not an external audit.

## Subject

- FIXG, `0ba068ebe0de1992df233e1575f820695c2d2395`: LKW startup ingestion recovery limited to the host tenant; a
  fail-closed host refuses to start when its recovery list or Slack tenant names another tenant.
- FIXH, `59c9700b833ed6edf11c8748c7838237873f5765`: DynamoDB document store query contract; tenant-bound claim,
  recovery and delayed promotion continue past foreign rows; padded tenant refused at worker binding.
- Checked at `15adfe1bb39399bd0b1c2473cacbb0af6830ad9e`, branch `ecs-s5-42-fixghv`.
- Claims: sections FIXG and FIXH of `CROSS_CUTTING_REGISTER_RECORD.md`, against V1 to V6 of
  `INDEPENDENT_CHECK_FIXF.md`.

## Verdicts

- FIXG (V1, V2, V4): CONFIRMED WITH FINDINGS. A bound recovery leaves other tenants' rows alone, and the refusal stops
  the start for both named settings. The background ingest consumer, which the authors did not trace, is not limited
  to the host tenant (G1).
- FIXH (V3, V5, V6): CONFIRMED WITH FINDINGS. No defect was found in the paging, the prefix and bound conditions or
  the unbound passes. The findings are about number types, per-poll cost and one remaining all-tenant pass.

## Findings

### G1 (MEDIUM, older than both diffs): the background ingest consumer is not limited to the host tenant

- `applications/local_workspace_application/host/artifact_retention.py:113-118` builds the covered tenants: the host
  tenant, every API key tenant, the file watcher tenant when enabled, and `lkw-background-proof` when the bus is on.
  `background_ingest/worker_handler.py:137` (`require_retention`) is the only limit on the tenant of a job; no
  comparison with the host tenant was found. `intergrax/queueing/providers/kafka/kafka_worker.py:189-231` passes the
  envelope tenant on.
- Reproduced: with host tenant `host` and watcher tenant `other-tenant`, the covered set is
  `('host', 'other-tenant', 'lkw-background-proof')`. The startup refusal does not look at the watcher tenant.
- By reading, not run: two bound hosts that share the Kafka topic and consumer group (the defaults are shared) can
  receive each other's jobs. A tenant outside the covered set fails in the handler, the worker records the job
  `FAILED` and commits the offset, so the owner host does not get it. Nothing of that tenant is indexed.
- Not determined: whether the host execution gate refuses a job of a covered tenant other than the host tenant.
- Verdict asked for the consumer: it can process a record of another tenant than the host's as far as the handler is
  concerned (covered set), and it can consume and fail another host's record.

### H1 (LOW): DynamoDB number round trip changes some values or refuses them

- `intergrax/integrations/_shared/p2/clients.py:52-70`. Reproduced over the fake table with the real boto3
  serializer: `1.0` reads back as the int `1`, `-0.0` as `0`, `1e20` as an int. An int of 40 digits, `1e200` and
  `1e-200` raise `decimal` exceptions, not a store error. `inf` and `nan` are refused by boto3 (`TypeError`). Bool,
  `0.1 + 0.2`, `10**37` and `2**63` keep value and type.
- Queue rows are read through `_float_field` and `_int_field`, so the queue is not affected (by reading). A caller
  that compares a serialized form of `data` across a round trip would see `1` for `1.0`. No such caller was searched.

### H2 (LOW): a bound claim reads all due foreign delayed rows on every poll

- `intergrax/queueing/providers/document_store/document_store_task_queue.py:785-824` and `:1100`. The delayed index
  has no tenant prefix.
- Reproduced (in-memory store): with 2000 due delayed rows of another tenant, one `claim_pending(tenant_id="a")`
  with `limit=8` issued 63 delayed queries, and the next idle poll 63 again. The queue lock is held meanwhile. The rows
  stay while their tenant has no running worker.
- The record states the cost as one read of every foreign row ahead; it recurs per poll. Before the change the pass
  read one page and could miss its own row.

### H3 (INFO): the wake republish pass still promotes every tenant's delayed rows

- `document_store_task_queue.py:935` (`pending_wake_candidates`) calls the promotion with no tenant. Reproduced: a due
  delayed row of another tenant is moved. Its caller `DurableWakeTaskQueue.republish_pending_wakes` takes no tenant.
  The record's sentence about a bound claim stays true.

### Smaller observations (INFO)

- The DynamoDB cursor key is `sha256("dynamodb:<region>:<table>")`, built from non-secret values, as for Cassandra. A
  forged cursor only moves the position inside the query that the caller already issues (by reading).
- A stored empty `data` reads back as the whole item including the key attributes. Older behaviour (the same
  `or item` fallback), reproduced.
- An operation record stored in the host's partition but naming another tenant makes bound recovery reconcile that
  tenant. It needs a corrupted record; reproduced by seeding one. No repair is proposed for this check.
- The bound locator scan relies on `next_cursor`. A store without it reads one page only (reproduced with a test
  double); every shipped store read here returns it.

### H4, LOW (test gap): two behaviours of the DynamoDB store are not held by a test

- Reproduced by mutation (m12, m14): a full-range read that stops after its first batch of rows, and a cursor codec
  that is not derived from region and table, both pass the DynamoDB test files run here. A later change could drop
  either without a red test; the code as checked is correct on both points by reading.

## Answers

1. Locator tenant against operation: the operation is read from the partition of the locator tenant, so a host-named
   locator of a foreign operation finds nothing and only that host-named locator row is removed. Rows that do not name
   the host tenant exactly are neither read into the result nor deleted.
2. Paging while rows are deleted: keyset cursor in row key order; a probe with 60 locators, malformed rows deleted
   during the scan returned all 30 own rows at the default limit and 3 at `limit=3`. A bound scan stops once it has its
   limit of rows; the unbound one reads one page.
3. `host_tenant_id` is `None` only for a host that does not fail closed; it keeps the former behaviour. The only
   production caller of `mount_managed_workspace_routes` found passes `host_bound_tenant_id`.
4. Listed and Slack tenants are stripped both at the refusal and where the recovery list is built, so a padded value of
   the host tenant does not unbind the worker (by reading; `_parse_tenant_ids`, `resolve_connected_source_host_mapping`).
5. DynamoDB conditions: 1500 random combinations of keys, prefix, inclusive bound, page limit 1 to 5 and service page
   cap gave the same rows as the plain filter, with the minimal number of pages, so no extra empty page at an exact
   limit. Cursors of another query or partition: none of the tried pairs was accepted.
6. Unbound queue passes: compared with the module at `8af0eeecab` on the in-memory store in four scenarios (up to 900
   orphan index rows and 700 tasks). Claim counts, recovered counts and the recorded query calls (partition, limit,
   prefix, result size, more pages) were equal.
7. Loops: the bound pass ends at the partition end or when a page does not advance in code point order; the in-memory
   and PostgreSQL helper, and by reading DynamoDB, order that way. A claim behind 300 orphan index rows found its task.

## Runs

- Targeted files of the brief, one process through `igx_bounded` (LKW ingestion recovery tenant, sync worker host
  binding, connected source host wiring, Slack companion lifecycle; `tests/unit/queueing/test_document_store*.py`;
  vendor knowledge `test_sync_runtime.py`; `test_dynamodb_query_paging.py`): 129 passed.
- Probe scripts under `.tmp/session/fixghv/` (not committed): DynamoDB, queue and LKW probes; the LKW probe file (5
  passed) ran from a temporary copy in the host tests directory, which was removed.

## Mutations

Each was applied alone to the product file and the original bytes were written back; `git status --short` showed no
product or test file afterwards. A first pass ran no test (pytest exit 4 from a flag of mine) and is not counted.

Test sets: LKW = the two LKW host files of the runs; queue = tenant scans, worker tenant binding and queue on
DynamoDB; DynamoDB = queue on DynamoDB and query paging.

| id | mutation | tests | result |
| --- | --- | --- | --- |
| m1 | startup recovery scans with no tenant | LKW | caught: 2 failed, 7 passed |
| m2 | bound locator scan reads one page only | LKW | caught: 1 failed, 8 passed |
| m3 | refusal ignores the Slack tenant | LKW | caught: 1 failed, 8 passed |
| m4 | no refusal of foreign recovery tenants | LKW | caught: 2 failed, 7 passed |
| m5 | bound scan bounded by pages, not own rows | queue | caught: 2 failed, 28 passed |
| m6 | delayed promotion not limited to the tenant | queue | caught: 2 failed, 28 passed |
| m7 | no tenant filter in the page helper | queue | caught: 7 failed, 23 passed |
| m8 | worker accepts a padded tenant | queue | caught: 2 failed, 28 passed |
| m9 | upper bound with prefix dropped | DynamoDB | caught: 2 failed, 14 passed |
| m10 | integral number read back as float | DynamoDB | caught: 1 failed, 15 passed |
| m11 | facade reads one service page | DynamoDB | caught: 6 failed, 10 passed |
| m12 | full-range read stops after one batch | DynamoDB | SURVIVED: 16 passed |
| m13 | get is not a consistent read | DynamoDB | caught: 1 failed, 15 passed |
| m14 | cursor codec not derived from region and table | DynamoDB | SURVIVED: 16 passed |
| m15 | bound recovery read not limited to the tenant | queue | caught: 2 failed, 28 passed |

## Not checked

- No DynamoDB, MongoDB, PostgreSQL, Cassandra, Kafka, Redis or model server was used.
- The LKW tests outside the files named above were not run, including the three that need `nomic-embed-text`, and the
  authors' larger runs were not repeated.
- The host execution gate was not traced for jobs of covered foreign tenants (G1).
- Missing conditional writes on DynamoDB and the padded tenant id accepted by enqueue are being repaired elsewhere and
  were not examined.
- The `.env.example` and README wording was read, not tried as a configuration file.
