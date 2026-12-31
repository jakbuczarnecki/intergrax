# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Kafka topic and consumer group names of a consumer bound to one tenant."""

from __future__ import annotations

import hashlib
import re

_MAX_NAME_LENGTH = 249
_NAME_CHARACTERS = re.compile(r"[A-Za-z0-9._-]+")
_UNSAFE_IN_LABEL = re.compile(r"[^A-Za-z0-9-]")
_LABEL_LENGTH = 40


def tenant_kafka_name(base: str, tenant_id: str) -> str:
    """Scope a topic or consumer group name to ``tenant_id``.

    The producer and the consumer of one tenant derive the name from here. The digest of the
    tenant id ends every name, so two tenants never get the same one whatever ``base`` an
    operator sets. The readable label has no ``.`` or ``_``, which Kafka treats as colliding.
    """
    if not tenant_id or tenant_id != tenant_id.strip():
        raise ValueError("a tenant-scoped Kafka name needs a canonical tenant id")
    label = _UNSAFE_IN_LABEL.sub("-", tenant_id)[:_LABEL_LENGTH]
    digest = hashlib.sha256(tenant_id.encode("utf-8")).hexdigest()[:32]
    name = f"{base}.{label}-{digest}"
    if len(name) > _MAX_NAME_LENGTH or not _NAME_CHARACTERS.fullmatch(name):
        raise ValueError("the Kafka base name is too long or has characters Kafka refuses")
    return name
