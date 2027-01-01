# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""PostgreSQL runtime persistence openers (DIST-SCALE-X P4-A)."""

from __future__ import annotations

import logging

from intergrax.integrations.providers.relational_store.postgresql.config import (
    PostgreSQLIntegrationConfig,
)
from intergrax.integrations.providers.relational_store.postgresql.session import (
    PostgreSQLConnectionProvider,
)
from intergrax.runtime.execution.decision_artifact_payload_codec import (
    DecisionArtifactPayloadCodecRegistry,
)
from intergrax.runtime.execution.postgresql_decision_checkpoint_persistence import (
    PostgreSQLDecisionCheckpointPersistence,
)
from intergrax.runtime.long_running.postgresql_task_checkpoint_store import (
    PostgreSQLTaskCheckpointStore,
    PostgreSQLUnreadPublicRowsError,
    unread_public_tables,
)

logger = logging.getLogger(__name__)


def open_postgresql_task_checkpoint_store(
    *,
    config: PostgreSQLIntegrationConfig | None = None,
    provider: PostgreSQLConnectionProvider | None = None,
    acknowledge_unread_public_rows: bool = False,
) -> PostgreSQLTaskCheckpointStore:
    """See ``PostgreSQLTaskCheckpointStore`` for rows left in ``public``."""
    return PostgreSQLTaskCheckpointStore(
        config=config,
        provider=provider,
        acknowledge_unread_public_rows=acknowledge_unread_public_rows,
    )


def open_postgresql_decision_checkpoint_store(
    *,
    config: PostgreSQLIntegrationConfig | None = None,
    provider: PostgreSQLConnectionProvider | None = None,
    payload_codecs: DecisionArtifactPayloadCodecRegistry,
    acknowledge_unread_public_rows: bool = False,
) -> PostgreSQLDecisionCheckpointPersistence:
    """With a schema other than ``public``, rows in ``public.decision_checkpoints`` refuse the open.

    ``acknowledge_unread_public_rows`` leaves them unread and warns, as for the task store.
    """
    if provider is None:
        provider = PostgreSQLConnectionProvider(config or PostgreSQLIntegrationConfig.from_env())
    # The store creates its table but not its schema, and search_path then falls back to public.
    with provider.transaction() as session:
        provider.ensure_schema_exists(session)
        unread = unread_public_tables(
            session,
            provider.tenant_schema,
            ("decision_checkpoints",),
            risk="a decision recorded there stays unseen and can be made again",
        )
        if unread and not acknowledge_unread_public_rows:
            raise PostgreSQLUnreadPublicRowsError(provider.tenant_schema, unread)
    if unread:
        logger.warning(
            "PostgreSQL rows in %s are not read by the store of schema %s and are left in place.",
            ", ".join(unread),
            provider.tenant_schema,
        )
    return PostgreSQLDecisionCheckpointPersistence(
        config=config,
        provider=provider,
        payload_codecs=payload_codecs,
    )
