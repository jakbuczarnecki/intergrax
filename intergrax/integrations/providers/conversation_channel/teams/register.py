# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Contribute the teams conversation channel to the ``teams`` catalog row.

The row is owned by ``notification_channel/teams``; this module only adds the
``conversation_channel`` category and contract spec (idempotent).
"""

from __future__ import annotations

from intergrax.integrations.providers.conversation_channel._shared_row import (
    augment_notification_row_with_conversation,
)
from intergrax.integrations.providers.conversation_channel.teams.bundle import (
    create_teams_conversation_channel_integration,
)
from intergrax.integrations.providers.conversation_channel.teams.contract_spec import CONTRACT_SPECS


def register_teams_integration(*, override: bool = False) -> None:
    del override
    from intergrax.integrations.providers.notification_channel.teams.register import (
        register_teams_integration as register_owner,
    )

    augment_notification_row_with_conversation(
        "teams",
        conversation_factory=create_teams_conversation_channel_integration,
        contract_specs=CONTRACT_SPECS,
        register_owner=register_owner,
    )
