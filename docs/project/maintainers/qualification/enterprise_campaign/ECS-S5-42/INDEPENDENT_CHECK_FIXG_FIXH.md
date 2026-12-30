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
- Missing conditional writes on DynamoDB and the padded tenant id accepted by enqueue were left out of the FIXG and FIXH
  check; their repair is checked in the FIXI section below.
- The `.env.example` and README wording was read, not tried as a configuration file.

## FIXI (added after the FIXG and FIXH check)

Made by the same AI agent, which did not write the repair. Product commit
`be2022a332138d68574ad9734f28a06f1e9799f5`, merged into this branch from `cd2cf602e2fe5f6bd3f58cbcfcf14914ded4040d`.
The claims (section FIXI of `CROSS_CUTTING_REGISTER_RECORD.md`) were read after the diff.

### Verdict

CONFIRMED WITH FINDINGS. Over the fake table, the three conditional writes compare the whole stored data, only
`ConditionalCheckFailedException` returns False, a table without the methods gives the plain store, and enqueue refuses
both forms of tenant id. One stated reason is wrong (I1).

### I1 (LOW): a padded tenant id could be claimed before the repair

- `intergrax/queueing/providers/document_store/document_store_task_queue.py`, `claim_task_for_wake` (used by
  `intergrax/queueing/worker/dispatcher.py:271`) takes `handle.tenant_id` as given. The record and the code comment at
  `enqueue` say no claim can serve a padded id.
- Reproduced with the queue module from before the repair over the DynamoDB fake: a row enqueued for `' a '` or `'a '`
  was claimed by `claim_task_for_wake`; `claim_pending` claimed none. An empty id was claimed by neither. Execution
  after the wake claim was not run.
- So for the wake path the refusal is a change of behaviour, not only a change from silent loss to an error.
- Callers read: LKW retention, Legal retention settings, the message bus tool and the vendor sync job strip the id.
  `intergrax/agents/persistence/compensation_enqueue.py:116` and
  `intergrax/runtime/task/worker_bootstrap.py` `schedule_artifact_retention_sweep` check only for blank and pass the
  id as given; a padded one now raises, and in the sweep the exception also ends the tick for the tenants after it (by
  reading). No shipped caller found passes a padded id into the sweep. The origin of the tenant id in the queued host
  adapter and the memory retention sweep was not traced.
- No other producer of queue rows was found: the queue partition names occur only in the queue module (search of
  `intergrax`, `applications`, `agents`, `scripts`).

### I2 (LOW, test gap): a table with only some conditional methods

- Mutation f6 (`all` changed to `any` in `intergrax/integrations/_shared/p2/factories.py`) passed all tests run. Such a
  store would claim compare-and-set and fail on the missing method.

### I3 (INFO): where the store stays without compare-and-set, silently

- A `DynamoDBDocumentStore` built directly from the class, or injected as `document_store` or `table`, is returned as
  it is, also over a table that offers conditional writes (reproduced). The same holds, by design, for a table without
  the three methods. The queue then has exclusion per instance only, and nothing is logged. The catalog factory's
  `as_document_store()` returns the conditional class (reproduced).
- The store does not declare that it survives a process restart, so the out-of-process wiring
  (`intergrax/applications/_shared/queue_worker_wiring.py`, `_assert_durable_task_store`) still refuses it
  (reproduced: the durability function returns False).

### I4 (INFO): comparison semantics against the other stores

- DynamoDB compares the whole `data` value, maps without order and numbers by value. By reading: MongoDB compares the
  embedded document exactly, PostgreSQL the serialized record including `ttl_seconds`, Cassandra the serialized `data`.
  All return False for a missing row.
- Reproduced: nested maps and lists, None, empty map and list, whole floats, `-0.0`, `1e20`, tuples and empty data all
  match both the read-back and the original data. A number written by another writer with more digits than a float, or
  an item without a `data` attribute, never matches.
- The empty-data observation of the FIXH check above no longer holds: empty data now reads back as empty.

### I5 (INFO, by reading): not covered by a fake

- The client library may send a write again after a lost reply; the second attempt then fails its condition and returns
  False although the write landed.
- The store ignores `ttl_seconds` (older), which now also applies to callers that need a conditional store.

### Runs

- `tests/unit/queueing/test_document_store*.py` and `tests/unit/integrations/providers/document_store`,
  `-m "not network"`, through `igx_bounded`: 186 passed, 5 deselected.
- Probe `.tmp/session/fixghv/probe_fixi.py` (not committed): the real table facade and boto3 condition and type
  serializers over an in-process fake table.

### Mutations

Each applied alone, the original bytes written back; no product or test file differed afterwards.

| id | mutation | result |
| --- | --- | --- |
| f1 | replace without condition | caught: 6 failed, 180 passed |
| f2 | delete without condition | caught: 5 failed, 181 passed |
| f3 | put-if-absent without condition | caught: 1 failed, 185 passed |
| f4 | every client error read as no match | caught: 3 failed, 183 passed |
| f5 | conditional table gets the plain store | caught: 11 failed, 175 passed |
| f6 | one conditional method is enough | SURVIVED: 186 passed |
| f7 | empty tenant accepted at enqueue | caught: 1 failed, 185 passed |
| f8 | padded tenant accepted at enqueue | caught: 6 failed, 180 passed |
| f9 | expected data not converted to Decimal | caught: 7 failed, 179 passed |
| f10 | empty data read as the whole item | caught: 1 failed, 185 passed |

### Not checked

- No DynamoDB was used; that the service evaluates equality on maps and lists as the fake does is not verified.
- Two processes writing at the same moment were not run.
- The register files changed by the FIXI record commit were not checked.
