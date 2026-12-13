# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Contribute the discord conversation channel to the ``discord`` catalog row.

The row is owned by ``notification_channel/discord``; this module only adds the
``conversation_channel`` category and contract spec (idempotent).
"""

from __future__ import annotations

from intergrax.integrations.providers.conversation_channel._shared_row import (
    augment_notification_row_with_conversation,
)
from intergrax.integrations.providers.conversation_channel.discord.bundle import (
    create_discord_conversation_channel_integration,
)
from intergrax.integrations.providers.conversation_channel.discord.contract_spec import CONTRACT_SPECS


def register_discord_integration(*, override: bool = False) -> None:
    del override
    from intergrax.integrations.providers.notification_channel.discord.register import (
        register_discord_integration as register_owner,
    )

    augment_notification_row_with_conversation(
        "discord",
        conversation_factory=create_discord_conversation_channel_integration,
        contract_specs=CONTRACT_SPECS,
        register_owner=register_owner,
    )
