# ECS-S5-42-RMQL record

RabbitMQ acknowledgement after settlement (`FIXT_RECORD.md`), on a real broker. Sets no qualification status.

## Run

- Code: `c1a70908db98107d5feb02304e0557f8ec381e4f` plus
  `tests/integration/queueing/providers/test_rabbitmq_settlement_live.py`. No product file changed.
- Broker: RabbitMQ 3.13.7, single node in a local Docker container, classic durable queues, reached on localhost.
- Real `RabbitMQMessageConsumer` and `RabbitMQWorker`; stores are in memory.

## Settlement: 7 passed

| Case | Observed |
|---|---|
| Handler running | Broker reports 0 ready, 1 unacknowledged; after the stored status and the acknowledgement 0 messages. |
| Worker process killed in the handler | Message back in the queue; a second worker gets it redelivered, runs it and acknowledges once. |
| Store fails writing the result | Released; redelivered; settled once the store works. The handler ran twice (at least once). |
| Connection closed by the broker (management API) in the handler | Status stored; the acknowledgement fails with `ConnectionClosedByBroker` (320) and is logged; redelivered and acknowledged without a second run. |
| Undecodable message, no tenant coverage | Removed; the loop ends with the decoding error, as the unit test states. |
| Past the redelivery limit | 21 returns, then `FAILED` with `redelivery_limit_exceeded`, removed. Pauses replaced through `sleep`. |
| `close()` with an unsettled message | Returned and redelivered. Consumer level, without a worker. |

The tests are marked `integration` and skip when no broker accepts a connection on localhost.

## Existing live tests: 4 passed

- Passed on the first run: `test_rabbitmq_transport_roundtrip`, `test_rabbitmq_worker_end_to_end`.
- Failed on the first run: `test_transport_switch_runtime[rabbitmq]`,
  `test_transport_concurrency_single_execution[rabbitmq]`. Both stopped while the worker was built
  (`AttemptLifecycleError: durable attempt lifecycle store required`, `admission_wiring.py:48`). No message
  was published, so that run showed nothing about the transport.
- Cause: outdated test setup. Their in-memory store did not declare `survives_process_restart`, which the
  worker admission path requires.
- Change (test files only): the store in both files now declares it, as the store in
  `test_rabbitmq_worker_integration.py` does. It stands in for the durable KV and proves nothing about KV
  durability. No assertion and no product code changed.
- Rerun of those two files with `-k rabbitmq`: 2 passed, 2 deselected. In the concurrency test two workers
  were started on one queue and the handler ran once for the one task. The count is read when the task
  reaches `SUCCEEDED`, and the test does not check that both consumers were attached by then.
- Not run: the Kafka parameters of those two files.

## Not covered

- Real network partition, heartbeat loss (a handler longer than the heartbeat), broker restart.
- Cluster, quorum queues, TLS.
- A durable store, and the ledger claim for keyed or effectful tasks.
- Tenant coverage refusal, and undecodable messages with coverage.
