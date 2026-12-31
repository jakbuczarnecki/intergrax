# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""Creating one Kafka topic ahead of the first publish to it."""

from __future__ import annotations

import logging

from confluent_kafka import KafkaError, KafkaException
from confluent_kafka.admin import AdminClient, NewTopic

_TIMEOUT_SECONDS = 60.0

_LOGGER = logging.getLogger(__name__)


def ensure_kafka_topic(
    *,
    bootstrap_servers: str,
    topic: str,
    partitions: int = 1,
    replication_factor: int = -1,
) -> bool:
    """
    Create ``topic``; False when it already exists (it is left as it is). Other refusals raise.

    ``replication_factor`` -1 is the broker's own default.
    """
    admin = AdminClient({"bootstrap.servers": bootstrap_servers})
    new_topic = NewTopic(topic, num_partitions=partitions, replication_factor=replication_factor)
    pending = admin.create_topics([new_topic], request_timeout=_TIMEOUT_SECONDS)
    try:
        pending[topic].result(timeout=_TIMEOUT_SECONDS)
    except KafkaException as exc:
        if exc.args[0].code() == KafkaError.TOPIC_ALREADY_EXISTS:
            _warn_about_other_partition_count(admin, topic, partitions)
            return False
        raise
    return True


def _warn_about_other_partition_count(admin: AdminClient, topic: str, partitions: int) -> None:
    """An existing topic keeps its partitions; say so when they differ from the requested count."""
    existing = len(admin.list_topics(topic=topic, timeout=_TIMEOUT_SECONDS).topics[topic].partitions)
    if existing != partitions:
        _LOGGER.warning(
            "Kafka topic %s already exists with %s partition(s), not %s; it is left as it is",
            topic,
            existing,
            partitions,
        )
