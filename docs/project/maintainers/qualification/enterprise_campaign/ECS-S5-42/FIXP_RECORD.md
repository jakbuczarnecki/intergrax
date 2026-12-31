# ECS-S5-42 FIXP - a broker-backed task queue can be closed

## Defect

`KafkaMessageBusIntegration.close()` calls `close()` on its client, a `KafkaTaskQueue`, which had
none. `ArtifactRetentionSweepSchedule.close()` runs in the `finally` of the background worker start,
so every stop of the Local Workspace background worker ended as a failed STARTUP bootstrap with
`AttributeError`, and a real startup error was hidden behind it.

## Cause

`BrokerBackedTaskQueueBase` defined no `close()`. `RabbitMQTaskQueue` shares the base and failed the
same way.

## Repair

- `BrokerBackedTaskQueueBase.close()`: present for every broker-backed queue, safe to repeat, does
  not close the shared KV store.
- `KafkaTaskQueue.close()`: asks a producer that buffers records to hand them over.
- `ConfluentKafkaMessageProducer.flush_pending()`: one flush bounded to 10 s (the publish bound);
  records still queued are logged, not raised.
- The producer is injected into the queue and is not shut down by it. `confluent_kafka.Producer` has
  no close call. RabbitMQ publishes with confirms and buffers nothing; its connection stays with the
  producer, as before.

## Results

- Red, before the repair: 5 of 5 new tests failed with `AttributeError: ... has no attribute 'close'`
  (`tests/unit/queueing/test_broker_task_queue_close.py`, `test_lkw_retention_schedule_close.py`).
- Green, after the repair: 161 passed (the new tests, the Kafka queue, producer, offset-commit,
  consumer and task-index unit files, the worker bootstrap conformance file, the LKW Kafka tenant
  isolation and publish-only bus files).

## Not run

Broad suites, CI, Docker, live Kafka or RabbitMQ. `confluent_kafka` is not installed here; the
producer is exercised over a stand-in client.
