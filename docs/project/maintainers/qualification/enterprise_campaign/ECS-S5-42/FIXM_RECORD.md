# ECS-S5-42-FIXM record

Base: `ec-integration` at `14e40e3919`. Five findings from `INDEPENDENT_CHECK_FIXJ.md` and `INDEPENDENT_CHECK_FIXG_FIXH.md`.
No live Kafka, DynamoDB or running containers were used; all provider behaviour is shown on in-process fakes.
Nothing under `intergrax/runtime/execution`, `pyproject.toml`, `uv.lock`, `.github` or `governance` changed.

## FIXJ-J1 - hosts of different tenants shared one Kafka topic and group

- Cause: the Local Workspace used the default topic and consumer group for every bound tenant, and the handler
  accepted every tenant of the covered set.
- Change: `tenant_kafka_name` (`intergrax/integrations/providers/message_bus/kafka/tenant_routing.py:17`) derives
  `<base>.<label>-<digest>`; producer, sweep bus, worker and file watcher use it through
  `applications/local_workspace_application/host/message_bus_wiring.py:37,64`, `host/background_worker_factory.py:173`
  and `file_watcher/sidecar.py:610`. The digest ends the name, so an operator setting a common base cannot make
  two tenants share. A record of a tenant the worker does not serve is republished unchanged to its owner's topic
  before any status write, then committed (`intergrax/queueing/providers/kafka/kafka_worker.py:244`); if the publish
  fails it stays uncommitted. A production-posture host serves its host tenant only (retention sweeps: the swept
  tenants, which it enqueues itself).
- Red first: `tests/host/test_lkw_kafka_tenant_isolation.py` (4 failed before). Added
  `tests/unit/queueing/test_kafka_worker_owner_handover.py`.
- Compatibility: messages left on an unsuffixed topic or under the unsuffixed group are not consumed after upgrade
  (drain first). A broker without automatic topic creation needs the derived topic created; compose topic setup still
  creates the base names. Events, status and results topics are not suffixed.
- Limits: hosts configured with different base names receive a handed-over record on a topic the owner does not read
  (kept on the broker, not delivered). The hand-over needs write access to the owner's topic; without it the worker
  stops on that record.
- Observation, not changed: with the message bus and Redis enabled, the HTTP host's catalog-built Kafka bus has no
  key-value store (read in code and a local probe), so it cannot publish. This predates the change.

## FIXGH-H1 - DynamoDB numbers changed type or value

- Cause: the service keeps a number by value; an integral float came back as an int; non-finite and out-of-range
  numbers raised library errors.
- Change: `intergrax/integrations/_shared/p2/clients.py:71-122`. Integral floats are stored as
  `{"intergrax:float": repr}`; `inf`, `nan` and numbers outside the service precision or range raise `ValueError`
  ("DynamoDB cannot store this number"). A data map whose only key is the tag is refused.
- Red first: `tests/unit/queueing/test_dynamodb_number_round_trip.py`.
- Compatibility: rows written as plain numbers read as before (an old `1.0` still reads as `1`; the lost type cannot
  be recovered), and conditions try the plain form too. A tagged value is a map in the table, not a number, for any
  outside reader. Code of the previous version reads a tagged value as a map.

## FIXGH-H2 - a bound claim read other tenants' delayed rows

- Cause: one delayed index for all tenants, filtered after reading.
- Change: `intergrax/queueing/providers/document_store/document_store_task_queue.py:87-92,1118-1160`: one delayed
  partition per tenant plus one over all tenants for unbound claims. Rows of the former shared index are moved, one
  page per claim, before promotion.
- Red first: `tests/unit/queueing/test_document_store_queue_delayed_index.py`.
- Compatibility: while the former index holds rows, a bound claim reads them once (including other tenants') to move
  them. A process of the previous version does not see rows written by this one: after a rollback, delayed tasks
  wait until this version runs again. Each delayed row now costs two writes.

## FIXGH-I3 - a store without compare-and-set was silent

- Change: warning at construction, for an injected table or store object lacking the conditional writes
  (`intergrax/integrations/_shared/p2/factories.py:103,130,145`). A warning, not a refusal: reading and writing over
  such an object is a supported use (an existing test builds it), and consumers that need compare-and-set already
  refuse a store that lacks it.
- Red first: `tests/unit/queueing/test_dynamodb_conditional_resend_and_ttl.py`.

## FIXGH-I5 - resent conditional write reported False; TTL ignored

- Change: each conditional write stamps the item with its own `write_id`; after a failed condition the row is
  re-read and only the own stamp counts (`clients.py:318-352`). `ttl_seconds` is stored as `expires_at` (epoch
  seconds); reads, queries and conditions treat an expired row as absent (`clients.py:124,167`,
  `factories.py:186,219`), as the MongoDB store does.
- Red first: same file as I3.
- Compatibility: rows written earlier carry no `expires_at` and do not expire. Removing expired rows from the table
  needs DynamoDB TTL enabled on `expires_at` by the operator. Expiry uses the client clock.
- Limits: a resent delete still answers False (a deleted row cannot say who deleted it). If another writer replaces
  the row between the landed write and the re-read, the answer is False.

## Existing tests changed

- `tests/unit/queueing/test_document_store_queue_on_dynamodb.py`: the fake table evaluates combined conditions
  (`AND`, `OR`, `<=`, `>`); no assertion changed.
- `tests/unit/queueing/test_document_store_queue_tenant_scans.py`: the delayed-index partition constant points to
  the all-tenant index; no assertion changed.
- `applications/local_workspace_application/tests/file_watcher/test_sidecar.py`: the failing bus factory double
  accepts keyword arguments; no assertion changed.

## Test runs

- Queue, document-store providers, vendor knowledge sync, D7: 887 passed, 5 deselected (`not network`).
- Workspace queue users, distributed-scale, tenant-boundary and background gates: 337 passed, 1 skipped, 6 deselected.
- Kafka, Local Workspace host, watcher and proof contracts: 486 passed, 5 failed. All 5 are compose checks that stop on
  the absent `applications/local_workspace_application/.env`; with a temporary copy of `.env.example` they pass
  (the compose and overlay selection of those two files: 44 passed).
- Not run: live Kafka and DynamoDB, the proof scripts, whole tiers, full CI.
