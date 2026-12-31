# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP20 production delta dispositions: the product repairs merged after RP19.

ECS-S5-42 FIXM, FIXN, FIXO, FIXP and FIXQ; ECS-S5-34 PGC, PGS and RMQ. One path-exact row per path, head =
a2c7430584 (head of ``ec-integration``). Each description was written from the diff. The witness is a test file that
exists and exercises the change (for a documentation, settings or script path, the tests of the behaviour it
describes). Which of them were run is recorded in ``REPIN_20.md``; a row is not a ``witness=PASS`` claim. Produced by
the implementer; not an independent verification.
"""

from __future__ import annotations

from typing import Final

# The merge of ECS-S5-42-FIXQ into ec-integration.
ECS_S2_01_RP20_QUALIFICATION_HEAD: Final[str] = "a2c74305842d7836cc53727bb5c894a4339af6a4"

ECS_S2_01_RP20_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "applications/local_workspace_application/.env.example",
        (
            "fcb2f4adbd: the Kafka task topic and consumer group names are documented as base names that get a suffix "
            "derived from the host tenant; events, status and results topics are not suffixed."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_kafka_tenant_isolation.py",
    ),
    (
        "applications/local_workspace_application/README.md",
        (
            "fcb2f4adbd, 4ec6618661, 02d9f31373: background jobs use the tenant-derived task topic and consumer group, "
            "and the topic setup step is named for use outside compose."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_kafka_topic_setup.py",
    ),
    (
        "applications/local_workspace_application/docker/docker-compose.kafka.yml",
        (
            "4ec6618661, 02d9f31373: a broker healthcheck, a failing-fast topic loop and a new lkw-kafka-tenant-topic "
            "service that creates the derived task topic before the worker starts. The stack was not started."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_kafka_topic_setup.py",
    ),
    (
        "applications/local_workspace_application/docker/file-watcher-e2e.compose.yml",
        (
            "fcb2f4adbd, 4ec6618661: the proof overlay makes the tenant-topic service use the watcher tenant and "
            "orders "
            "it before the services that publish or consume."
        ),
        "tests/unit/applications/local_workspace_application/test_lkw_file_watcher_e2e_proof.py",
    ),
    (
        "applications/local_workspace_application/docs/LKW_7_FILE_WATCHER_VERIFICATION.md",
        ("4ec6618661: the verification text names the tenant-derived task topic instead of intergrax.tasks."),
        "tests/unit/applications/local_workspace_application/test_lkw_file_watcher_e2e_proof_receipt.py",
    ),
    (
        "applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md",
        ("4ec6618661: the proof text names the tenant-derived task topic instead of intergrax.tasks."),
        "tests/unit/applications/local_workspace_application/test_lkw_file_watcher_e2e_proof_receipt.py",
    ),
    (
        "applications/local_workspace_application/file_watcher/sidecar.py",
        (
            "fcb2f4adbd, 4ec6618661, 02d9f31373: the watcher publishes to the topic of the host tenant; a fail-closed "
            "host refuses a recovery or watcher tenant other than its own at start, and a host environment failure is "
            "reported under its own error id."
        ),
        "applications/local_workspace_application/tests/file_watcher/test_sidecar.py",
    ),
    (
        "applications/local_workspace_application/host/artifact_retention.py",
        (
            "02d9f31373: require_covered_retention_sweeps replaces the registered sweep with one that runs only for a "
            "tenant retention covers."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py",
    ),
    (
        "applications/local_workspace_application/host/background_worker_constructor.py",
        (
            "fcb2f4adbd, 4ec6618661, 02d9f31373: the default worker takes the tenant topic, consumer group and tenant "
            "coverage from the factory."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py",
    ),
    (
        "applications/local_workspace_application/host/background_worker_factory.py",
        (
            "fcb2f4adbd, 4ec6618661, 02d9f31373: the worker binds the topic, consumer group, coverage and sweep bus to "
            "its host tenant, refuses foreign recovery tenants at start when fail-closed and wraps the retention sweep."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py",
    ),
    (
        "applications/local_workspace_application/host/factory.py",
        (
            "ed25e05f5a: with the message bus enabled the HTTP host puts a Kafka bus with Redis KV state on its tenant "
            "topic into the built tool context."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_http_host_message_bus.py",
    ),
    (
        "applications/local_workspace_application/host/kafka_topic_setup.py",
        ("4ec6618661: new setup command that creates the task topic of the configured host tenant."),
        "applications/local_workspace_application/tests/host/test_lkw_kafka_topic_setup.py",
    ),
    (
        "applications/local_workspace_application/host/message_bus_wiring.py",
        (
            "fcb2f4adbd, ed25e05f5a, 4ec6618661: the task topic and consumer group are derived from the host "
            "tenant, the "
            "bus requires a tenant id, and topic creation for that tenant is added."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_kafka_tenant_isolation.py",
    ),
    (
        "applications/local_workspace_application/host/recovery_tenants.py",
        (
            "4ec6618661: new module with the refusal of a configured recovery or watcher tenant other than the host "
            "tenant, moved from the workspace routes and shared by host, worker and watcher."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py",
    ),
    (
        "applications/local_workspace_application/scripts/run-lkw-background-task-proof.bat",
        ("02d9f31373: the reviewer hint names the tenant-derived task topic. The script was not run."),
        "tests/unit/applications/local_workspace_application/test_lkw_file_watcher_e2e_proof_receipt.py",
    ),
    (
        "applications/local_workspace_application/scripts/run-lkw-background-task-proof.py",
        (
            "fcb2f4adbd, 4ec6618661: the proof resolves the host tenant, inspects the derived topic and requires "
            "its own "
            "task id on it. The script was not run."
        ),
        "tests/unit/applications/local_workspace_application/test_lkw_file_watcher_e2e_proof_receipt.py",
    ),
    (
        "applications/local_workspace_application/scripts/run-lkw-file-watcher-e2e-proof.py",
        (
            "fcb2f4adbd, 4ec6618661: the receipt names the derived task topic of the host tenant. The script was "
            "not run."
        ),
        "tests/unit/applications/local_workspace_application/test_lkw_file_watcher_e2e_proof_receipt.py",
    ),
    (
        "applications/local_workspace_application/serving/workspace_routes.py",
        ("4ec6618661: the recovery-tenant refusal moved to host/recovery_tenants.py; the routes call it."),
        "applications/local_workspace_application/tests/file_watcher/test_sidecar.py",
    ),
    (
        "applications/local_workspace_application/tests/file_watcher/test_sidecar.py",
        (
            "fcb2f4adbd, 02d9f31373: tests of the tenant topic used by the watcher, its start refusal and the host "
            "environment error id; the bus double accepts keyword arguments."
        ),
        "applications/local_workspace_application/tests/file_watcher/test_sidecar.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py",
        (
            "02d9f31373: tests that a job of another tenant ends refused without reaching its owner's topic, and "
            "that the"
            " sweep refuses an uncovered tenant."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_http_host_message_bus.py",
        ("ed25e05f5a: new test: the strict HTTP host publishes the proof job to the topic of its tenant."),
        "applications/local_workspace_application/tests/host/test_lkw_http_host_message_bus.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_kafka_tenant_isolation.py",
        (
            "fcb2f4adbd, 4ec6618661, 02d9f31373: new tests: hosts of different tenants get different task topics and "
            "consumer groups, and sweeps of swept tenants run."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_kafka_tenant_isolation.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_kafka_topic_setup.py",
        (
            "4ec6618661, 02d9f31373: new tests of the topic setup command, its replication factor and the warning for "
            "another partition count."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_kafka_topic_setup.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_publish_only_bus.py",
        ("4ec6618661: new test: a publish-only bus opens no consumer."),
        "applications/local_workspace_application/tests/host/test_lkw_publish_only_bus.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_retention_schedule_close.py",
        ("0fc32793ef: new test: closing the retention sweep schedule of the Kafka bus succeeds."),
        "applications/local_workspace_application/tests/host/test_lkw_retention_schedule_close.py",
    ),
    (
        "intergrax/integrations/_shared/p2/clients.py",
        (
            "fcb2f4adbd, 4ec6618661: DynamoDB values keep type and value or are refused, conditional writes recognise "
            "their own resent write by write_id, ttl_seconds is stored and honoured, and paging past expired rows asks "
            "for larger pages."
        ),
        "tests/unit/queueing/test_dynamodb_number_round_trip.py",
    ),
    (
        "intergrax/integrations/_shared/p2/factories.py",
        (
            "fcb2f4adbd, 4ec6618661: a DynamoDB store or injected object without conditional writes is announced "
            "with a "
            "warning; conditions skip expired items."
        ),
        "tests/unit/queueing/test_dynamodb_conditional_resend_and_ttl.py",
    ),
    (
        "intergrax/integrations/providers/document_store/postgresql/bundle.py",
        ("0027b77839: the document store turns on reuse of idle connections of its provider."),
        "tests/unit/integrations/providers/document_store/test_postgresql_connection_reuse.py",
    ),
    (
        "intergrax/integrations/providers/document_store/postgresql/client.py",
        ("0027b77839: close() of the store closes the idle reused connections."),
        "tests/unit/integrations/providers/document_store/test_postgresql_connection_reuse.py",
    ),
    (
        "intergrax/integrations/providers/message_bus/kafka/bundle.py",
        (
            "fcb2f4adbd, 4ec6618661, 02d9f31373: the publish-only bus opens no consumer, topic creation is "
            "exposed, and "
            "the worker accepts a tenant coverage."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_publish_only_bus.py",
    ),
    (
        "intergrax/integrations/providers/message_bus/kafka/config.example.yaml",
        ("02d9f31373: documents topic_replication_factor."),
        "applications/local_workspace_application/tests/host/test_lkw_kafka_topic_setup.py",
    ),
    (
        "intergrax/integrations/providers/message_bus/kafka/config.py",
        (
            "02d9f31373: new topic_replication_factor setting, default the broker's own; the file was also "
            "reformatted by"
            " the pre-commit format rule."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_kafka_topic_setup.py",
    ),
    (
        "intergrax/integrations/providers/message_bus/kafka/opens.py",
        (
            "fcb2f4adbd, 4ec6618661, 02d9f31373: opener of the one-topic creation call and pass-through of the tenant "
            "coverage to the worker."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_kafka_topic_setup.py",
    ),
    (
        "intergrax/integrations/providers/message_bus/kafka/tenant_routing.py",
        (
            "fcb2f4adbd: new tenant_kafka_name: a topic or group name scoped to one tenant, ending in a digest of the "
            "tenant id."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_kafka_tenant_isolation.py",
    ),
    (
        "intergrax/integrations/providers/message_bus/rabbitmq/bundle.py",
        ("4cfecd0d04: a queue built by the bundle factory without an injected producer closes the producer it built."),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_reconnect.py",
    ),
    (
        "intergrax/integrations/providers/message_bus/rabbitmq/opens.py",
        ("4cfecd0d04: the task queue opener marks a producer it built as closed with the queue."),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_reconnect.py",
    ),
    (
        "intergrax/integrations/providers/relational_store/postgresql/session.py",
        (
            "0027b77839, e07946b0d1, 678965f6b9: opt-in bounded pool of idle connections with time-limited reset and "
            "rollback, idle-race closure, and a schema check that creates only a missing schema under an advisory lock."
        ),
        "tests/unit/integrations/providers/relational_store/test_postgresql_connection_reuse.py",
    ),
    (
        "intergrax/queueing/providers/broker_task_queue_base.py",
        (
            "0fc32793ef: close() exists on every broker-backed queue and is safe to repeat; type annotations were "
            "modernised."
        ),
        "tests/unit/queueing/test_broker_task_queue_close.py",
    ),
    (
        "intergrax/queueing/providers/document_store/document_store_task_queue.py",
        (
            "fcb2f4adbd: delayed rows are indexed per tenant and over all tenants; a bound claim reads only its "
            "tenant's "
            "partition, and rows of the former shared index are moved as claims meet them."
        ),
        "tests/unit/queueing/test_document_store_queue_delayed_index.py",
    ),
    (
        "intergrax/queueing/providers/kafka/confluent_kafka_message_producer.py",
        ("0fc32793ef: flush_pending() sends what is buffered within a bounded wait and logs what stays queued."),
        "tests/unit/queueing/test_broker_task_queue_close.py",
    ),
    (
        "intergrax/queueing/providers/kafka/confluent_kafka_topic.py",
        (
            "4ec6618661, 02d9f31373: new creation of one topic ahead of the first publish; an existing topic is "
            "left as "
            "it is, with a warning for another partition count."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_kafka_topic_setup.py",
    ),
    (
        "intergrax/queueing/providers/kafka/kafka_delivery.py",
        ("02d9f31373: new KafkaTenantCoverage; an envelope tenant with surrounding blanks is unusable."),
        "tests/unit/queueing/test_kafka_worker_tenant_coverage.py",
    ),
    (
        "intergrax/queueing/providers/kafka/kafka_task_queue.py",
        ("0fc32793ef: close() hands over the records a buffering producer still holds."),
        "tests/unit/queueing/test_broker_task_queue_close.py",
    ),
    (
        "intergrax/queueing/providers/kafka/kafka_worker.py",
        (
            "fcb2f4adbd, 4ec6618661, 02d9f31373: a worker with a tenant coverage refuses a record of an "
            "uncovered tenant "
            "before reading its status, records the refusal under the host tenant and then commits."
        ),
        "tests/unit/queueing/test_kafka_worker_tenant_coverage.py",
    ),
    (
        "intergrax/queueing/providers/rabbitmq/rabbitmq_channel.py",
        ("4cfecd0d04: new holder of one connection and channel that reopens them after a loss."),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_reconnect.py",
    ),
    (
        "intergrax/queueing/providers/rabbitmq/rabbitmq_message_consumer.py",
        (
            "4cfecd0d04: poll() reopens a lost connection and drops it after a failed get; a closed consumer does not "
            "reopen."
        ),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_reconnect.py",
    ),
    (
        "intergrax/queueing/providers/rabbitmq/rabbitmq_message_producer.py",
        (
            "4cfecd0d04: the producer reopens a lost connection before publishing, never repeats a publish, serialises "
            "concurrent publishes and gains close()."
        ),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_reconnect.py",
    ),
    (
        "intergrax/queueing/providers/rabbitmq/rabbitmq_task_queue.py",
        ("4cfecd0d04: close() closes a producer only when it was built for that queue."),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_reconnect.py",
    ),
    (
        "intergrax/runtime/long_running/postgresql_task_checkpoint_store.py",
        (
            "e07946b0d1: the store creates its missing tenant schema before its tables and warns when public already "
            "holds checkpoint rows it will not read."
        ),
        "tests/unit/runtime/long_running/test_postgresql_checkpoint_schema.py",
    ),
    (
        "intergrax/runtime/persistence/postgresql_opens.py",
        ("e07946b0d1: the decision checkpoint opener ensures the tenant schema before building the store."),
        "tests/unit/runtime/long_running/test_postgresql_checkpoint_schema.py",
    ),
)
