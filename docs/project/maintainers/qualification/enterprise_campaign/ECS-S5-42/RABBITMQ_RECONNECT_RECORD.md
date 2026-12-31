# ECS-S5-34-RMQ - the RabbitMQ producer and consumer recover after a lost connection

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`.
This record sets no qualification status and no `PASS`.

## Defect

In the physical Docker run (`../ECS-S5-34/PHYSICAL_DOCKER_RUN_20261231.md`, finding 2: P5 RabbitMQ
outage and chaos N-03) the producer never published again after a broker stop and start: 93 attempts,
92 errors, `recovered=False`.

## Cause

`RabbitMQMessageProducer` and `RabbitMQMessageConsumer` each opened one `BlockingConnection` and one
channel in `__init__` and never replaced them.

## Change

- `rabbitmq_channel.py`: one holder of the connection and channel. It opens new ones when the held
  ones are reported closed, and drops them after a failure. A failed reopening raises
  `RuntimeError("RabbitMQ connection could not be opened")` and can be tried again.
- Producer: reopens with `confirm_delivery` and declares the queue before each publish. A lock
  serialises the connection. `close()` added; a closed producer does not reopen.
- Consumer: `poll()` reopens (with the queue declaration); a failed `basic_get` drops the connection.
  A closed consumer does not reopen.
- `RabbitMQTaskQueue.close()` closes a producer only when it was built for that queue
  (`closes_producer`, default off; set by `open_rabbitmq_task_queue` and the two bundle factories).
- Bounded waits: connecting keeps the pika defaults (one attempt, socket 10 s, bring-up 15 s per
  address). pika sets no limit for a connection the broker has blocked, so
  `blocked_connection_timeout` is now 30 s. A publisher waits at most 60 s for the lock and then
  gets an error with nothing sent.

## Decisions

- Repeat (points 1 and 2): after `basic_publish` was called nothing is sent again; a missing
  confirmation is an uncertain outcome and stays an error. If `queue_declare` finds a connection
  that was already held to be gone, one new connection is tried within the same call: nothing was
  published, so this cannot duplicate, and an idle connection closed by the broker (heartbeat,
  restart) does not fail the first publish after it. A new connection that fails is not retried.
- Threads (point 4): the task queue holds one producer and is reachable from host threads (for
  example the artifact retention schedule next to request handling), so concurrent publishes are
  possible. The lock covers the whole publish, because the pika connection is not thread safe.
- Close (point 5): an injected producer stays open.
- Consumer and worker (point 6): `basic_get` keeps `auto_ack=True` and `poll()` does not repeat it.
  `RabbitMQWorker.start()` has no error handling, so a poll error still ends the loop. No record was
  found that calls this intended supervision; its behaviour is unchanged. A caller that polls again
  gets a new connection.

## Tests

- Red, before the change: `tests/unit/queueing/rabbitmq/test_rabbitmq_reconnect.py` 13 failed,
  1 passed (the injected producer, already left open).
- Green: that file with `test_rabbitmq.py` and `test_broker_task_queue_close.py`: 22 passed.
- `tests/unit/queueing`: 605 passed. `tests/unit/integrations/providers/message_bus`: 14 passed.

## Not proved

No live broker was used; the fake connection and channel stand in for pika. The P5 RabbitMQ outage
and chaos N-03 were not rerun. Behaviour on a half-open TCP connection during a confirmation wait
relies on pika's heartbeat and was not tested. The broker worker loop still ends on a poll error, so
a worker that must survive a broker outage needs an outside restart of its loop, as before.
