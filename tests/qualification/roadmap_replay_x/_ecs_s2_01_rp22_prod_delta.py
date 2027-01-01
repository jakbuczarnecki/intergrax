# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP22 production delta dispositions: the product repairs merged after RP21.

ECS-S5-42 FIXT, FIXU and DSQ. One path-exact row per path, head = 0486a92e06 (the last of their product commits).
Each description was written from the diff. The witness is a test file that exists and covers the change. Which of
them were run is recorded in ``REPIN_22.md``; a row is not a ``witness=PASS`` claim. Produced by the implementer; not
an independent verification.
"""

from __future__ import annotations

from typing import Final

# ECS-S5-42-DSQ on ecs-s5-42-dsq; it contains the FIXT and FIXU product commits.
ECS_S2_01_RP22_QUALIFICATION_HEAD: Final[str] = "0486a92e06665fb0d412fd66ad8cdf7e1f06dcc4"

ECS_S2_01_RP22_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "intergrax/applications/_shared/agent_runtime_governance_wiring.py",
        (
            "1ceb19322d: apply_agent_runtime_governance_to_config takes an optional audit_sink and passes it to the "
            "boundary factory."
        ),
        "tests/unit/runtime/agent_governance/test_governance_audit_sink_capacity.py",
    ),
    (
        "intergrax/integrations/_shared/document_store_query_support.py",
        (
            "0486a92e06: the keyset cursor read and the page build of a query without equalities and sort move here "
            "(keyset_after_row_key, keyset_page), shared by the DynamoDB and PostgreSQL stores. Cursor bytes are "
            "unchanged."
        ),
        "tests/unit/integrations/providers/document_store/test_postgresql_query_pushdown.py",
    ),
    (
        "intergrax/integrations/_shared/p2/clients.py",
        (
            "dacb889b34: a refused conditional write carries the stored item (ConditionNotHeld), so the DynamoDB "
            "store skips reads and write forms that cannot match. 0486a92e06: DynamoDBDocumentStore.query uses the "
            "shared keyset helpers."
        ),
        "tests/unit/queueing/test_dynamodb_failed_condition_item.py",
    ),
    (
        "intergrax/integrations/_shared/p2/factories.py",
        (
            "dacb889b34: DynamoDB conditional writes ask for ReturnValuesOnConditionCheckFailure=ALL_OLD and return "
            "the deserialized item of a refusal in a falsy result."
        ),
        "tests/unit/queueing/test_dynamodb_failed_condition_item.py",
    ),
    (
        "intergrax/integrations/providers/document_store/postgresql/client.py",
        (
            "0486a92e06: partition, prefix, upper bound and, without equalities and sort, cursor, order and limit "
            "are in SQL with collation C. A new table gets the index (partition_key, row_key COLLATE C) under an "
            "advisory lock; an existing table is not changed."
        ),
        "tests/unit/integrations/providers/document_store/test_postgresql_query_pushdown.py",
    ),
    (
        "intergrax/integrations/providers/message_bus/kafka/bundle.py",
        (
            "dacb889b34: build_kafka_transport requires tenant_coverage and hands it to the worker; None is the "
            "explicit choice of every tenant."
        ),
        "tests/unit/queueing/test_worker_coverage_binding.py",
    ),
    (
        "intergrax/integrations/providers/message_bus/rabbitmq/bundle.py",
        (
            "dacb889b34: build_rabbitmq_transport requires tenant_coverage and hands it to the worker; None is the "
            "explicit choice of every tenant."
        ),
        "tests/unit/queueing/test_worker_coverage_binding.py",
    ),
    (
        "intergrax/queueing/contracts/message_consumer.py",
        (
            "dacb889b34: adds ReceivedMessage and the SettlingMessageConsumer protocol (receive, acknowledge, "
            "release); poll keeps its contract."
        ),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_consumer_settlement.py",
    ),
    (
        "intergrax/queueing/providers/broker_worker_base.py",
        (
            "dacb889b34: the rules for which errors fail a task on a transport with redelivery move here from the "
            "Kafka worker, unchanged, so the RabbitMQ worker uses them too."
        ),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_worker_settlement.py",
    ),
    (
        "intergrax/queueing/providers/kafka/kafka_worker.py",
        ("dacb889b34: uses the failure classification of the broker worker base instead of its own copy."),
        "tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py",
    ),
    (
        "intergrax/queueing/providers/rabbitmq/rabbitmq_message_consumer.py",
        (
            "dacb889b34: adds receive, acknowledge and release; a received message stays unacknowledged on its "
            "channel until settled. poll still acknowledges on receipt."
        ),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_consumer_settlement.py",
    ),
    (
        "intergrax/queueing/providers/rabbitmq/rabbitmq_worker.py",
        (
            "dacb889b34: with a settling consumer the worker acknowledges after the message is settled, releases it "
            "otherwise, and counts redeliveries in the KV store up to a limit."
        ),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_worker_settlement.py",
    ),
    (
        "intergrax/runtime/agent_governance/audit.py",
        (
            "1ceb19322d: InMemoryGovernanceAuditSink keeps at most capacity events (default 10000), drops the "
            "oldest, counts them, warns once and locks record and read."
        ),
        "tests/unit/runtime/agent_governance/test_governance_audit_sink_capacity.py",
    ),
    (
        "intergrax/runtime/resilience/dependency_attempt_execution_boundary.py",
        (
            "1ceb19322d: the acquire future is registered only while its handoff is still in flight, so a finished "
            "one is not kept."
        ),
        "tests/unit/runtime/resilience/test_dependency_attempt_boundary_acquire_registry.py",
    ),
    (
        "intergrax/runtime/task/worker_bootstrap.py",
        (
            "dacb889b34: the sweep handler handed to on_artifact_services is the tenant-restricted one, an empty "
            "tenant list covers no tenant, and production composition with an artifact store requires the list."
        ),
        "tests/unit/queueing/test_worker_coverage_binding.py",
    ),
    (
        "intergrax/runtime/transport/bootstrap.py",
        ("dacb889b34: build_transport requires tenant_coverage and passes it to the Kafka and RabbitMQ builders."),
        "tests/unit/queueing/test_worker_coverage_binding.py",
    ),
    (
        "intergrax/runtime/wiring/agent_runtime_governance_factory.py",
        (
            "1ceb19322d: build_agent_runtime_governance_boundary takes an optional audit_sink; without one it uses "
            "the bounded in-memory sink."
        ),
        "tests/unit/runtime/agent_governance/test_governance_audit_sink_capacity.py",
    ),
)
