# ECS-S5-42-FIXT record

Item: repair of `RMQ-AUTO-ACK-LOSS`, the remaining parts of `FIXQ-COVERAGE-BINDING` and `FIXM-F14`.
Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`.

## Rows

| Row | Result |
|---|---|
| RMQ-AUTO-ACK-LOSS | Closed. The shipped worker acknowledges after the message is settled. Limits below. |
| FIXQ-COVERAGE-BINDING | Partly closed. Open: a constructor with `**kwargs` dropping the coverage, a host that runs the sweep handler of `compose_worker_artifact_services` itself, lab-mode Nexus composition without sweep tenant ids. |
| FIXM-F14 | The avoidable requests are removed; the remaining ones are needed, see below. |
| F18 (`INDEPENDENT_CHECK_FIXO.md`) | Resent-delete test added. |

## RabbitMQ acknowledgement

- `SettlingMessageConsumer` (`receive`, `acknowledge`, `release`) is the consumer with a settle step. One message is
  unsettled at a time; a second `receive` is refused.
- The worker acknowledges once the handler finished, or a terminal failure or refusal is recorded, or an undecodable
  message was dropped. Otherwise it releases the message (`basic_nack`, requeue) and waits with the growing pause.
- An acknowledgement goes only over the channel that delivered the message. If that channel is gone, the broker
  redelivers; a task with a terminal status is then acknowledged without running.
- `close()` with an unsettled message leaves it to redelivery.
- `poll` (`MessageConsumer`) keeps acknowledging on receipt: at most once, as its docstring says. A consumer without a
  settle step behaves as before.

### What an operator of a RabbitMQ worker sees

- Delivery is at least once: a message can arrive again.
- An error that is neither the handler's nor the message's (for example the store is unavailable) no longer records
  `FAILED`; the message is redelivered.
- A handler failure is recorded, acknowledged and still ends the worker loop, as before.
- A message with unusable fields is recorded `FAILED` and the loop continues. A failed write of a refusal entry leaves
  the message for redelivery.
- A message redelivered 20 times is recorded `FAILED` with `redelivery_limit_exceeded: outcome uncertain after N
  redeliveries` and acknowledged (about 8 minutes of growing pauses). The count is kept in the key-value store for 30
  days. No exchange, dead-letter queue or queue argument changed.
- The status is written after the result, so a terminal status always has its result.

### Limits

- A handler running longer than the heartbeat loses the connection and the message is redelivered while the first run
  goes on. The idempotency ledger claim prevents a second run for a task with an idempotency key or an effectful
  handler. A task without a key and without an effect has no claim and can run twice at the same time.
- Waits on a held ledger claim are not counted towards the limit, so such a message holds the head of the queue until
  the claim's lease ends.
- Verified with in-memory doubles and a fake pika channel only; no live broker.

## Tenant coverage binding

- `build_kafka_transport`, `build_rabbitmq_transport` and `build_transport` require `tenant_coverage`; `None` is the
  explicit choice of serving every tenant.
- Nexus worker composition: in production mode an `artifact_store` without `artifact_sweep_tenant_ids` is refused at
  start. The sweep handler given to `on_artifact_services` is restricted too. An empty list covers no tenant.
- `wire_optional_queue_execution` passes an empty list by default: a sweep task submitted to a durable Celery worker
  composed with an artifact store and no tenant ids is now refused with `tenant_not_covered_by_artifact_retention`.
- Open: an injected Local Workspace worker constructor with `**kwargs` can drop `tenant_coverage` unseen. Telling it
  apart needs signature reflection, which the production guard of `background_worker_factory.py`
  (`test_production_worker_seam_sources_have_no_qualification_tokens`) forbids. The default constructor names the
  parameter; only qualification and tests inject another.
- Open: `compose_worker_artifact_services` (`intergrax/runtime/execution/agent_runtime_context.py`) returns an
  unrestricted `sweep_handler` to a host that calls it directly. The directory is frozen for this item.
- Open: lab-mode Nexus composition without sweep tenant ids stays unrestricted (an existing test pins it).

## DynamoDB failed conditions

- Conditional writes ask for `ReturnValuesOnConditionCheckFailure="ALL_OLD"` (present in botocore well before the
  minimum `boto3>=1.34`; checked offline through a real boto3 table with a botocore stubber on 1.42.31).
- A refused insert now costs one request (was two). A refused replace or delete of a row that holds another value costs
  one request (was two or three).
- Still needed for correctness: the second write when the stored row holds the plain number form of the expected value
  (only that write can match it); and the read and the second form when the refusal returns no item (the row is absent,
  or the service does not return it), because the two cannot be told apart.
- A resent delete still answers `False`; the deleted row carries nothing that tells whose delete it was.
- A table injected by a caller may keep answering a plain `bool`.

## Red and green

| Set | Result |
|---|---|
| New acknowledgement tests on the unchanged code | 22 failed, 2 passed (the two pin unchanged behaviour) |
| New coverage tests on the unchanged code | 8 failed, 2 passed (one of the eight is the reverted constructor check) |
| New DynamoDB tests on the unchanged code | 3 failed, 4 passed (the four pin correctness and F18) |
| `tests/unit/queueing`, `-m "not network"` | 692 passed |
| Dependents (test files naming a changed symbol, message bus providers) | 2347 passed, 1 failed (the guard above) |
| The two constructor test files after the revert | 10 passed |

## Changed existing tests

No assertion was removed or weakened.

| File | Change and reason |
|---|---|
| `tests/unit/queueing/test_transport_bootstrap_composition.py` | passes `tenant_coverage=None`: now required |
| `tests/integration/runtime/transport/test_transport_concurrency.py`, `test_transport_switch.py` | same (not run, they need a broker) |
| `tests/unit/runtime/task/test_worker_retention_composition.py` | production composition names sweep tenant ids: now required |
| `tests/unit/queueing/test_document_store_queue_on_dynamodb.py` | the fake table accepts the new request argument and returns the item with a refusal |
| `tests/unit/queueing/test_dynamodb_conditional_resend_and_ttl.py` | the fake `put_item` accepts the new request argument |
