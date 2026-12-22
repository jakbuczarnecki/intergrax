# © Artur Czarnecki. All rights reserved.

"""Pre-freeze trial only: one Kafka worker process over a live broker and Redis."""

from __future__ import annotations

import json
import logging
import os
import time

import redis
from intergrax.distributed.contracts.kv_store import KVDurabilityAttestation, KVDurabilityMechanism
from intergrax.distributed.providers.redis_idempotency_store import RedisIdempotencyStore
from intergrax.distributed.providers.redis_kv_store import RedisKVStore
from intergrax.integrations.providers.message_bus.kafka.bundle import create_kafka_worker
from intergrax.queueing.providers.kafka.confluent_kafka_message_consumer import (
    ConfluentKafkaMessageConsumer,
)
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_declares_external_side_effects,
    mark_background_task_external_effects_via_runtime_tool_invoker,
)
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel

BROKER = "localhost:9092"
TASK_NAME = "trial_effect"


class TrialOutput(BaseModel):
    value: str


def redis_client() -> redis.Redis:
    return redis.Redis(host="localhost", port=6379)


def kv_store(client: redis.Redis, prefix: str) -> RedisKVStore:
    return RedisKVStore(
        client,
        key_prefix=prefix,
        durability_attestation=KVDurabilityAttestation(
            mechanism=KVDurabilityMechanism.REDIS_AOF_FSYNC_EVERYSEC,
            attested_by="pre-freeze-trial",
            procedure_ref="pre-freeze-trial",
        ),
    )


def effects_key(prefix: str, run_id_text: str) -> str:
    return f"{prefix}:effects:{run_id_text}"


def build_registry(client: redis.Redis, prefix: str) -> TaskExecutionRegistry:
    # The effect is counted per request marker carried in the payload, not per execution run id.
    def handler(*, tenant_id, run_id, payload, idempotency_key, execution_identity):
        body = json.loads(payload.decode("utf-8"))
        count = client.rpush(effects_key(prefix, body["marker"]), f"pid={os.getpid()} at={time.time()}")
        if count == 1:
            time.sleep(float(body.get("sleep", 0)))
        client.rpush(f"{prefix}:finished:{body['marker']}", str(time.time()))
        return ToolExecutionResult(success=True, output=TrialOutput(value="OK"), error=None)

    mark_background_task_declares_external_side_effects(handler)
    mark_background_task_external_effects_via_runtime_tool_invoker(handler)
    registry = TaskExecutionRegistry()
    registry.register(TASK_NAME, handler)
    return registry


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(process)d %(levelname)s %(name)s %(message)s")
    topic = os.environ["TRIAL_TOPIC"]
    group = os.environ["TRIAL_GROUP"]
    prefix = os.environ["TRIAL_PREFIX"]
    extra: dict[str, str] = {}
    if os.environ.get("TRIAL_MAX_POLL_MS"):
        extra = {"max.poll.interval.ms": os.environ["TRIAL_MAX_POLL_MS"], "session.timeout.ms": "6000"}

    client = redis_client()
    consumer = ConfluentKafkaMessageConsumer(bootstrap_servers=BROKER, group_id=group, topic=topic, extra_config=extra)
    worker = create_kafka_worker(
        kv_store=kv_store(client, prefix),
        execution_registry=build_registry(client, prefix),
        idempotency_store=RedisIdempotencyStore(client),
        bootstrap_servers=BROKER,
        topic=topic,
        consumer_group=group,
        consumer=consumer,
        events_topic=os.environ["TRIAL_EVENTS_TOPIC"],
        status_topic=os.environ["TRIAL_STATUS_TOPIC"],
        results_topic=os.environ["TRIAL_RESULTS_TOPIC"],
        poll_timeout_seconds=0.5,
        causal_evidence_persistence=InMemoryCausalEvidencePersistence(),
    )
    worker.start()


if __name__ == "__main__":
    main()
