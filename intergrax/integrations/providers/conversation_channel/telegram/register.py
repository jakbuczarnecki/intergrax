# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Contribute the telegram conversation channel to the ``telegram`` catalog row.

The row is owned by ``notification_channel/telegram``; this module only adds the
``conversation_channel`` category and contract spec (idempotent).
"""

from __future__ import annotations

from intergrax.integrations.providers.conversation_channel._shared_row import (
    augment_notification_row_with_conversation,
)
from intergrax.integrations.providers.conversation_channel.telegram.bundle import (
    create_telegram_conversation_channel_integration,
)
from intergrax.integrations.providers.conversation_channel.telegram.contract_spec import CONTRACT_SPECS


def register_telegram_integration(*, override: bool = False) -> None:
    del override
    from intergrax.integrations.providers.notification_channel.telegram.register import (
        register_telegram_integration as register_owner,
    )

    augment_notification_row_with_conversation(
        "telegram",
        conversation_factory=create_telegram_conversation_channel_integration,
        contract_specs=CONTRACT_SPECS,
        register_owner=register_owner,
    )
