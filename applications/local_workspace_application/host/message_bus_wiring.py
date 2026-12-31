# © Artur Czarnecki. All rights reserved.

"""LKW Kafka message-bus wiring for platform background-task proof (LKW.4E)."""

from __future__ import annotations

import os
from collections.abc import Callable

from intergrax.contracts.task_artifacts import ARTIFACT_RETENTION_SWEEP_TASK_NAME
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.integrations.contracts.message_bus import MessageBus
from intergrax.integrations.contracts.shipped_manifests import KAFKA, REDIS
from intergrax.integrations.providers.key_value_cache.redis.bundle import create_redis_kv_store
from intergrax.integrations.providers.message_bus.kafka.bundle import (
    create_kafka_message_bus,
    resolve_kafka_config,
)
from intergrax.integrations.providers.message_bus.kafka.tenant_routing import tenant_kafka_name
from intergrax.integrations.registry.profile import IntegrationProfile


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def local_workspace_message_bus_enabled() -> bool:
    return _env_bool("LOCAL_WORKSPACE_ENABLE_MESSAGE_BUS", default=False) or _env_bool(
        "LOCAL_WORKSPACE_ENABLE_KAFKA_MESSAGE_BUS",
        default=False,
    )


def lkw_kafka_task_names(tenant_id: str) -> tuple[str, str]:
    """Task topic and consumer group of the host bound to ``tenant_id``.

    The configured (or default) names are the base; every producer and the worker of one host
    derive theirs here.
    """
    config = resolve_kafka_config()
    return tenant_kafka_name(config.topic, tenant_id), tenant_kafka_name(config.consumer_group, tenant_id)


def lkw_record_owner_topic(
    *,
    served_tenant_ids: tuple[str, ...],
    swept_tenant_ids: tuple[str, ...],
) -> Callable[[str, str], str | None]:
    """Name the owner's task topic for a record this host must not serve, else ``None``."""

    def owner_topic(tenant_id: str, task_name: str) -> str | None:
        own = swept_tenant_ids if task_name == ARTIFACT_RETENTION_SWEEP_TASK_NAME else served_tenant_ids
        # A padded tenant id names no host; the execution gate refuses it as before.
        if tenant_id in own or tenant_id != tenant_id.strip():
            return None
        return lkw_kafka_task_names(tenant_id)[0]

    return owner_topic


def create_local_workspace_kafka_message_bus(
    *,
    tenant_id: str,
    kv_store: DistributedKVStore | None = None,
) -> MessageBus:
    """Kafka TaskQueue of the host bound to ``tenant_id``, with Redis KV state."""
    topic, consumer_group = lkw_kafka_task_names(tenant_id)
    store = kv_store or create_redis_kv_store()
    return create_kafka_message_bus(kv_store=store, topic=topic, consumer_group=consumer_group)


def materialize_local_workspace_message_bus_profile(
    profile: IntegrationProfile,
) -> IntegrationProfile:
    """
    When message bus is enabled, keep serializable catalog bindings on the profile.

    The live Kafka bus with Redis KV is composed by
    ``create_local_workspace_kafka_message_bus`` at each process composition root;
    a bus resolved from these catalog bindings alone has no KV store and cannot publish.
    """
    if not local_workspace_message_bus_enabled():
        return profile

    options = dict(profile.options)
    options.setdefault(REDIS.slug, {})
    options.setdefault(KAFKA.slug, {})
    return profile.model_copy(
        update={
            "key_value_cache": profile.key_value_cache or REDIS,
            "message_bus": profile.message_bus or KAFKA,
            "options": options,
        }
    )
