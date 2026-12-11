# SPDX-FileCopyrightText: Intergrax contributors
# SPDX-License-Identifier: Apache-2.0

"""SQLite binding of the runtime registry projection descriptor store."""

from __future__ import annotations

from intergrax.agent_distribution.sqlite_stores import (
    SqliteAgentDistributionDatabase,
    SqliteRuntimeRegistryProjectionDescriptorStore,
    decode_versioned_payload,
)
from intergrax.applications._shared.registry_projection_descriptor import (
    SCHEMA_RUNTIME_REGISTRY_PROJECTION_DESCRIPTOR_V1,
    RuntimeRegistryProjectionDescriptor,
)


def build_sqlite_registry_projection_descriptor_store(
    database: SqliteAgentDistributionDatabase,
) -> SqliteRuntimeRegistryProjectionDescriptorStore[RuntimeRegistryProjectionDescriptor]:
    """Bind the Tier-0 SQLite descriptor store to the Tier-3 descriptor record."""
    return SqliteRuntimeRegistryProjectionDescriptorStore(
        database,
        decode=lambda payload: decode_versioned_payload(
            RuntimeRegistryProjectionDescriptor,
            payload,
            SCHEMA_RUNTIME_REGISTRY_PROJECTION_DESCRIPTOR_V1,
        ),
    )


__all__ = ["build_sqlite_registry_projection_descriptor_store"]
