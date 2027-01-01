# Architecture Reopen Record - MESSAGING

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `c410fc49e24dc8bb1d31e8384d80171322b1c426`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0007. Freeze remains in force for all unaffected surfaces.

## Trigger and scoped surface

Trigger: Public queueing contract, retry and recovery semantics and a persisted queue layout change; several changes are breaking.

Change: RabbitMQ acknowledges after settlement with at most 20 redeliveries; workers require a tenant coverage; Kafka topics and groups are tenant aware; the document-store queue is tenant bound and splits its delayed index; the transport builders require a new argument; production worker bootstrap can now refuse to start.

Surfaces: Retry and recovery ownership; persistence contract semantics; composition roots; provider implementations. Exactly these 27 held paths; `intergrax/runtime/execution` is not among them.

- `intergrax/applications/_shared/queue_worker_wiring.py`
- `intergrax/integrations/providers/message_bus/kafka/bundle.py`
- `intergrax/integrations/providers/message_bus/kafka/config.example.yaml`
- `intergrax/integrations/providers/message_bus/kafka/config.py`
- `intergrax/integrations/providers/message_bus/kafka/opens.py`
- `intergrax/integrations/providers/message_bus/kafka/tenant_routing.py`
- `intergrax/integrations/providers/message_bus/rabbitmq/bundle.py`
- `intergrax/integrations/providers/message_bus/rabbitmq/opens.py`
- `intergrax/queueing/contracts/message_consumer.py`
- `intergrax/queueing/providers/broker_task_queue_base.py`
- `intergrax/queueing/providers/broker_worker_base.py`
- `intergrax/queueing/providers/document_store/colocated_worker.py`
- `intergrax/queueing/providers/document_store/document_store_task_queue.py`
- `intergrax/queueing/providers/kafka/confluent_kafka_message_producer.py`
- `intergrax/queueing/providers/kafka/confluent_kafka_topic.py`
- `intergrax/queueing/providers/kafka/kafka_delivery.py`
- `intergrax/queueing/providers/kafka/kafka_task_queue.py`
- `intergrax/queueing/providers/kafka/kafka_worker.py`
- `intergrax/queueing/providers/rabbitmq/rabbitmq_channel.py`
- `intergrax/queueing/providers/rabbitmq/rabbitmq_message_consumer.py`
- `intergrax/queueing/providers/rabbitmq/rabbitmq_message_producer.py`
- `intergrax/queueing/providers/rabbitmq/rabbitmq_task_queue.py`
- `intergrax/queueing/providers/rabbitmq/rabbitmq_worker.py`
- `intergrax/queueing/providers/tenant_coverage.py`
- `intergrax/runtime/task/worker_bootstrap.py`
- `intergrax/runtime/transport/bootstrap.py`
- `intergrax/runtime/vendor_knowledge/sync_runtime.py`

## Affected invariants

INV-3, INV-4, INV-7; REL-2, REL-3, REL-4, REL-7. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: Messages could be lost before settlement and workers could serve tenants they do not cover.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Acknowledge early and rely on the task store: rejected, loses messages. (b) Unlimited redelivery: rejected, poison messages. (c) Settle then acknowledge with a bound, and a required coverage: chosen.

## Compatibility and migration

Builders `build_transport`, `build_kafka_transport`, `build_rabbitmq_transport` need `tenant_coverage`; production bootstrap with an artifact store needs the tenant list. Drain unsuffixed Kafka topics before switching. The delayed index split migrates the shared partition; run old and new workers together only if that is tested.

## Recertification scope

Gate families 4, 5, 6, 13, 12 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Live broker proofs (Kafka, RabbitMQ) at the publication revision, under the Operator's environment rules.

Existing check: AI sessions. FIXH (`59c9700b83`), FIXJ (`a175ad647b`), FIXM (`b2ffb31304`), FIXO (`e31f284a23`, reading only, no test run), FIXF (`b56cb484e4`).

Open: No independent check found for the RabbitMQ settlement, channel, producer and consumer files, the queueing contract and the transport builder. Several Kafka files changed after every checked revision. No tested upgrade path for the delayed index or for unsuffixed topics.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: revert the group's changes to the `G2` blobs with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must pass the group tests before it is merged; IDENTITY underlies TOOL_AUTHORIZATION and cannot be reverted alone.
