# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""Creating one Kafka topic ahead of the first publish to it."""

from __future__ import annotations

from confluent_kafka import KafkaError, KafkaException
from confluent_kafka.admin import AdminClient, NewTopic

_TIMEOUT_SECONDS = 60.0


def ensure_kafka_topic(
    *,
    bootstrap_servers: str,
    topic: str,
    partitions: int = 1,
    replication_factor: int = 1,
) -> bool:
    """Create ``topic``; False when it already exists (it is left as it is). Other refusals raise."""
    admin = AdminClient({"bootstrap.servers": bootstrap_servers})
    new_topic = NewTopic(topic, num_partitions=partitions, replication_factor=replication_factor)
    pending = admin.create_topics([new_topic], request_timeout=_TIMEOUT_SECONDS)
    try:
        pending[topic].result(timeout=_TIMEOUT_SECONDS)
    except KafkaException as exc:
        if exc.args[0].code() == KafkaError.TOPIC_ALREADY_EXISTS:
            return False
        raise
    return True
