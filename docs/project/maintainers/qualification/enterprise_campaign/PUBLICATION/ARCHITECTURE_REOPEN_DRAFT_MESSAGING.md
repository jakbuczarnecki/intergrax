# Architecture Reopen Record - MESSAGING

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `d008cb682d2f687dfb735671490953e5cacef6b5`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0008. Freeze remains in force for all unaffected surfaces.

## Precondition

`held_path_freeze.v1.json` has phase `POST_FREEZE` (OD-AHE-01, 2027-01-01), so exception records are read. No phase switch is part of the campaign's publication. This record and HPX-0008 are drafts: they allow nothing until the Operator approves the exception after recertification and independent review. Numbering starts at HPX-0002 because HPX-0001 is taken on `development` by Adaptive Harness; records are append-only and the last record that lists a path governs it. The inventory, the path list and the blob hashes of exception record draft HPX-0008 must be regenerated at the final candidate; they were not regenerated here.

## Trigger and scoped surface

Trigger: Public queueing contract, retry and recovery semantics and a persisted queue layout change; several changes are breaking.

Change: RabbitMQ acknowledges after settlement with at most 20 redeliveries; the transport builders require a tenant coverage argument that accepts `None`; Kafka integration supports tenant-scoped topics and groups; the document-store queue is tenant bound and splits its delayed index; production-mode worker bootstrap needs a sweep tenant list, so it can now refuse to start.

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

INV-3, INV-4, INV-5, INV-7, INV-8; REL-2, REL-3, REL-4, REL-6, REL-7. Assessment: INV-5 applies because of the new `SettlingMessageConsumer` contract and the new mandatory builder argument. INV-8 applies because the worker now decides by tenant coverage. REL-6: an unusable message or an exhausted redelivery limit ends as dropped or `FAILED`, not as success. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: Messages could be lost before settlement and workers could serve tenants they do not cover.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Acknowledge early and rely on the task store: rejected, loses messages. (b) Unlimited redelivery: rejected, poison messages. (c) Settle then acknowledge with a bound, and a required coverage: chosen.

## Compatibility and migration

The builders `build_rabbitmq_transport` and `build_kafka_transport` require `tenant_coverage` and accept `None`; `create_rabbitmq_worker` and `create_kafka_worker` default to `None`, which serves every tenant. A production-mode worker registry with an artifact store needs the sweep tenant list. Tenant-suffixed Kafka names are derived by the LKW host (group `LKW_HOST`). The document-store delayed index is split; old and new workers must not share a queue.

Delivered by the fix package (ECS-S5-42-FIXW): Kafka and RabbitMQ enqueue refuse an empty or padded tenant id; a coverage without its host tenant is rejected; padded sweep tenant ids are refused; the RabbitMQ worker retries DNS failures.

Installer texts: `MIGRATION_AND_ROLLBACK.md` A-6.1 to A-6.6; order rules in its section 1.

## Recertification scope

Gate families 4, 5, 6, 13, 12 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Live broker proofs (Kafka, RabbitMQ) at the publication revision, under the Operator's environment rules.

Existing check: AI sessions. FIXH (`59c9700b83`), FIXJ (`a175ad647b`), FIXM (`b2ffb31304`), FIXO (`e31f284a23`, reading only, no test run), FIXF (`b56cb484e4`).

Open: No independent check found for the RabbitMQ settlement, channel, producer and consumer files, the queueing contract and the transport builder. Several Kafka files changed after every checked revision. No tested upgrade path for the delayed index or for unsuffixed topics.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: restore the group's files to their `G2` versions with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must be built and pass the group tests before it is merged. Stop workers first. Also: let delayed rows become due and run before the revert, because `G2` does not read the new delayed indexes; drain the tenant-suffixed Kafka topics and groups (B-M2); leftover redelivery count keys expire after 30 days. Do not restore this group while `LKW_HOST` stays.
